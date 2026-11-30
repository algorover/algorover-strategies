from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class _WilderAdx:
    def __init__(self, di_length: int, adx_length: int) -> None:
        self._di_length = di_length
        self._adx_length = adx_length
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._plus_dm_sum = 0.0
        self._minus_dm_sum = 0.0
        self._tr_sum = 0.0
        self._plus_di = 0.0
        self._minus_di = 0.0
        self._dx_sum = 0.0
        self._count = 0
        self._dx_count = 0
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        self._count += 1
        if self._count <= self._di_length:
            self._plus_dm_sum += plus_dm
            self._minus_dm_sum += minus_dm
            self._tr_sum += tr
            if self._count == self._di_length:
                self._plus_di = 100.0 * self._plus_dm_sum / self._tr_sum
                self._minus_di = 100.0 * self._minus_dm_sum / self._tr_sum
                di_sum = self._plus_di + self._minus_di
                dx = 100.0 * abs(self._plus_di - self._minus_di) / di_sum if di_sum else 0.0
                self._dx_sum += dx
                self._dx_count = 1
            return
        self._plus_dm_sum = self._plus_dm_sum - self._plus_dm_sum / self._di_length + plus_dm
        self._minus_dm_sum = self._minus_dm_sum - self._minus_dm_sum / self._di_length + minus_dm
        self._tr_sum = self._tr_sum - self._tr_sum / self._di_length + tr
        self._plus_di = 100.0 * self._plus_dm_sum / self._tr_sum
        self._minus_di = 100.0 * self._minus_dm_sum / self._tr_sum
        di_sum = self._plus_di + self._minus_di
        dx = 100.0 * abs(self._plus_di - self._minus_di) / di_sum if di_sum else 0.0
        self._dx_count += 1
        if self._dx_count <= self._adx_length:
            self._dx_sum += dx
            if self._dx_count == self._adx_length:
                self.value = self._dx_sum / self._adx_length
                self.initialized = True
            return
        self.value = ((self._adx_length - 1) * self.value + dx) / self._adx_length
        self.initialized = True


STRATEGY_SLUG = "hedging-oscillation-reversal-flip"


class HedgingOscillationReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    envelope_length: PositiveInt = 20
    envelope_percent: PositiveFloat = 1.0
    adx_di_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 30.0
    stoch_period_k: PositiveInt = 50
    stoch_smooth_k: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HedgingOscillationReversalFlip(Strategy):
    """BB + envelope + ADX + smoothed stochastic reversal entries with signal exits.

    FMZ index 4395 (对冲震荡反转策略Hedging-Oscillation-Reversal-Strategy.md).
    Short when close exceeds BB/envelope upper bands, ADX < 30 and smoothed stoch > 50;
    long when mirrored below lower bands with stoch < 50. Exits follow Pine
    ``strategy.close`` booleans verbatim. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-19: stoch min/max window uses exactly ``stoch_period_k`` bars.

    Despite the name this is a single netting position (no simultaneous long and short
    legs). Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. When a Pine close boolean or an opposite entry
    signal fires while a position is open, the position is closed reduce-only first and
    any new entry is deferred until ``on_position_closed`` proves the account flat with
    no pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed signal bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending. A position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HedgingOscillationReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._env_basis = SimpleMovingAverage(int(config.envelope_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_period_k))
        self._lows: deque[float] = deque(maxlen=int(config.stoch_period_k))
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_smooth_k) + 2)
        self._adx = _WilderAdx(int(config.adx_di_length), int(config.adx_length))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        short_sig, long_sig, short_exit, long_exit = signals
        close = bar.close.as_double()

        signal_close = False
        if is_short and short_exit:
            signal_close = True
            is_short = False
        if is_long and long_exit:
            signal_close = True
            is_long = False

        side: OrderSide | None = None
        if short_sig and not is_short:
            side = OrderSide.SELL
        elif long_sig and not is_long:
            side = OrderSide.BUY
        if in_position and (signal_close or side is not None):
            # Close first; any entry opens only once actually flat with nothing pending.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stoch_smoothed(self) -> float | None:
        period = int(self.config.stoch_period_k)
        if len(self._highs) < period or len(self._lows) < period:
            return None
        low_min = min(self._lows)
        high_max = max(self._highs)
        close = self._closes[-1]
        if high_max == low_min:
            raw = 50.0
        else:
            raw = 100.0 * (close - low_min) / (high_max - low_min)
        self._raw_stoch.append(raw)
        if len(self._raw_stoch) < int(self.config.stoch_smooth_k):
            return None
        window = list(self._raw_stoch)[-int(self.config.stoch_smooth_k) :]
        return sum(window) / len(window)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._bb_basis.update_raw(close)
        self._env_basis.update_raw(close)
        self._adx.update(high, low, close)
        if not self._bb_basis.initialized or not self._env_basis.initialized or not self._adx.initialized:
            return None
        dev = float(self.config.bb_mult) * (_pine_stdev(self._closes, int(self.config.bb_length)) or 0.0)
        basis = float(self._bb_basis.value)
        upper = basis + dev
        lower = basis - dev
        env = float(self._env_basis.value)
        pct = float(self.config.envelope_percent) / 100.0
        upper_env = env * (1.0 + pct)
        lower_env = env * (1.0 - pct)
        stock = self._stoch_smoothed()
        if stock is None:
            return None
        adx = self._adx.value
        if not trade:
            return None
        short_sig = close > upper and close > upper_env and adx < float(self.config.adx_threshold) and stock > 50.0
        long_sig = close < lower and close < lower_env and adx < float(self.config.adx_threshold) and stock < 50.0
        short_exit = close < lower or close < lower_env or stock < 50.0
        long_exit = close > lower or close > lower_env or stock > 50.0
        return short_sig, long_sig, short_exit, long_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._bb_basis.reset()
        self._env_basis.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._adx = _WilderAdx(int(self.config.adx_di_length), int(self.config.adx_length))

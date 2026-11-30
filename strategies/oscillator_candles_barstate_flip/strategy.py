from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "oscillator-candles-barstate-flip"


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            self._seed.clear()
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _OscStoch:
    """Pine ``stoch(source, longlength, shortlength, length)`` on chart high/low."""

    def __init__(self, lookback: int, smooth_k: int, smooth_d: int) -> None:
        self._lookback = lookback
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self._sources: deque[float] = deque(maxlen=lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._raw_k: deque[float] = deque(maxlen=smooth_k + smooth_d + 4)
        self._k_smooth: deque[float] = deque(maxlen=smooth_d + 4)

    def update(self, source: float, high: float, low: float) -> float | None:
        self._sources.append(source)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._sources) < self._lookback:
            return None
        hh = max(self._highs)
        ll = min(self._lows)
        raw = 50.0 if hh == ll else 100.0 * (source - ll) / (hh - ll)
        self._raw_k.append(raw)
        k1 = _sma(self._raw_k, self._smooth_k)
        if k1 is None:
            return None
        self._k_smooth.append(k1)
        return _sma(self._k_smooth, self._smooth_d)

    def reset(self) -> None:
        self._sources.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()


class OscillatorCandlesBarstateFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_lookback: PositiveInt = 9
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    atr_length: PositiveInt = 30
    stop_multiplier: PositiveFloat = 4.0
    target_multiplier: PositiveFloat = 3.0
    use_wicks: bool = True
    consider_wicks_for_delay: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OscillatorCandlesBarstateFlip(Strategy):
    """Stochastic oscillator-candle barState entries with sticky exits.

    FMZ index 5645 (震荡K线量化交易策略Oscillator-Candles-Momentum-Trading-Strategy.md).
    Default Pine oscillator is stoch; ``f_getBuySellStops`` barState drives entries:
    long when ``barState == 1``, close long when ``barState == -1``; short when
    ``barState == -1``, close short when ``barState == 1``.     ``useHTFPivot=false``
    default (no HTF pivot filter). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-21: Pine ``rma`` ATR seed + barState on oscillator stops that may be
    negative; removed erroneous ``> 0`` guards on derived stops.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The oscillator-space stops are
    signal state, not price loss exits; V3 adds ``stop_loss_pct`` from the actual
    average fill checked on completed bars. A stop hit, or a net position without a
    strategy position record (e.g. after a restart), cancels open orders and closes
    reduce-only, latched until actually flat with nothing pending.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    added percent stop and exit latch.
    """

    def __init__(self, config: OscillatorCandlesBarstateFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.stoch_lookback)
        smooth_k = int(config.stoch_smooth_k)
        smooth_d = int(config.stoch_smooth_d)
        self._o_open = _OscStoch(lookback, smooth_k, smooth_d)
        self._o_close = _OscStoch(lookback, smooth_k, smooth_d)
        self._o_high = _OscStoch(lookback, smooth_k, smooth_d)
        self._o_low = _OscStoch(lookback, smooth_k, smooth_d)
        self._atr = _WilderRma(int(config.atr_length))
        self._bar_state = 0
        self._buy_stop: float | None = None
        self._sell_stop: float | None = None
        self._buy_stop_derived: float | None = None
        self._sell_stop_derived: float | None = None
        self._prev_o_close: float | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        state = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return
        buy_entry, buy_exit, sell_entry, sell_exit = state
        side = None
        if buy_entry and not is_long:
            side = OrderSide.BUY
        elif sell_entry and not is_short:
            side = OrderSide.SELL
        exit_now = (buy_exit and is_long) or (sell_exit and is_short) or (side is not None and in_position)
        if exit_now:
            # Close first; any flip entry opens only once actually flat.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_o_close = self._prev_o_close

        o_open = self._o_open.update(open_, high, low)
        o_close = self._o_close.update(close, high, low)
        o_high = self._o_high.update(high, high, low)
        o_low = self._o_low.update(low, high, low)
        if None in (o_open, o_close, o_high, o_low):
            self._prev_o_close = o_close
            return None

        if prev_o_close is None:
            self._prev_o_close = o_close
            return None

        tr = max(o_high, prev_o_close) - min(o_low, prev_o_close)
        atr = self._atr.update(tr)
        if atr is None:
            self._prev_o_close = o_close
            return None

        stop_mult = float(self.config.stop_multiplier)
        target_mult = float(self.config.target_multiplier)
        use_wicks = self.config.use_wicks
        consider_delay = self.config.consider_wicks_for_delay

        buy_stop = o_close - atr * stop_mult
        sell_stop = o_close + atr * stop_mult
        buy_stop_derived = buy_stop
        sell_stop_derived = sell_stop
        high_target = o_high if use_wicks else o_close
        low_target = o_low if use_wicks else o_close
        high_delay = o_high if consider_delay else o_close
        low_delay = o_low if consider_delay else o_close

        prev_buy_derived = self._buy_stop_derived
        prev_sell_derived = self._sell_stop_derived
        if prev_buy_derived is not None and prev_sell_derived is not None:
            if high_target > prev_sell_derived:
                self._bar_state = 1
            elif low_target < prev_buy_derived:
                self._bar_state = -1

        buy_mult = stop_mult if self._bar_state == 1 else target_mult
        sell_mult = stop_mult if self._bar_state == -1 else target_mult
        buy_stop = o_close - atr * buy_mult
        sell_stop = o_close + atr * sell_mult
        if self._bar_state == 1:
            if self._buy_stop is not None:
                buy_stop = max(buy_stop, self._buy_stop)
            if self._sell_stop is not None:
                sell_stop = max(sell_stop, self._sell_stop)
        elif self._bar_state == -1:
            if self._buy_stop is not None:
                buy_stop = min(buy_stop, self._buy_stop)
            if self._sell_stop is not None:
                sell_stop = min(sell_stop, self._sell_stop)

        buy_stop_derived = buy_stop
        sell_stop_derived = sell_stop
        if (
            prev_sell_derived is not None
            and prev_buy_derived is not None
            and high_delay < prev_sell_derived
            and low_delay > prev_buy_derived
        ):
            buy_stop_derived = prev_buy_derived
            sell_stop_derived = prev_sell_derived

        self._buy_stop = buy_stop
        self._sell_stop = sell_stop
        self._buy_stop_derived = buy_stop_derived
        self._sell_stop_derived = sell_stop_derived
        self._prev_o_close = o_close

        if not trade:
            return None
        buy_entry = self._bar_state == 1
        buy_exit = self._bar_state == -1
        sell_entry = self._bar_state == -1
        sell_exit = self._bar_state == 1
        return buy_entry, buy_exit, sell_entry, sell_exit

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _clear_exit_state(self) -> None:
        return None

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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._o_open.reset()
        self._o_close.reset()
        self._o_high.reset()
        self._o_low.reset()
        self._atr.reset()
        self._bar_state = 0
        self._buy_stop = None
        self._sell_stop = None
        self._buy_stop_derived = None
        self._sell_stop_derived = None
        self._prev_o_close = None
        self._exit_pending = False
        self._deferred_entry = None

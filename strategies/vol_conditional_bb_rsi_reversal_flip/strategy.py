from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vol-conditional-bb-rsi-reversal-flip"


class _WilderAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class _Sma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


class _Ema:
    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._gain = _WilderAverage(period)
        self._loss = _WilderAverage(period)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        gain_avg = self._gain.update(max(change, 0.0))
        loss_avg = self._loss.update(max(-change, 0.0))
        if gain_avg is None or loss_avg is None:
            return
        self.initialized = True
        if loss_avg == 0.0:
            self.value = 100.0 if gain_avg > 0.0 else 50.0
        else:
            rs = gain_avg / loss_avg
            self.value = 100.0 - 100.0 / (1.0 + rs)


class VolConditionalBbRsiReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dmi_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 1.8
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    adx_trend_threshold: PositiveFloat = 35.0
    atr_min_sma_length: PositiveInt = 10
    atr_min_factor: PositiveFloat = 0.5
    stop_loss_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 3.5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class VolConditionalBbRsiReversalFlip(Strategy):
    """Bar proxy for selective option selling on reversal setups.

    FMZ index 3990. Short on bearish EMA stack, RSI overbought and upper BB touch
  when ADX below threshold and ATR above its SMA floor (sell-call proxy). Long on
    mirrored oversold lower-band setup (sell-put proxy). ATR brackets refreshed from
    close. Indian session filter omitted for 24/7 crypto. Source 1h bars.

    Review 2026-08-18: ATR floor uses SMA(atr,10) per Pine, not Wilder smooth.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source ATR brackets are re-anchored to each close, so they are kept as signal exits
    and an added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry, then latches
    (cancel orders, keep closing) until flat with nothing pending; a position without a
    strategy record is closed the same way. A reversal closes reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders.
    """

    def __init__(self, config: VolConditionalBbRsiReversalFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema50 = _Ema(int(config.ema_fast_length))
        self._ema200 = _Ema(int(config.ema_slow_length))
        self._rsi = _WilderRsi(int(config.dmi_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._atr = _WilderAverage(int(config.dmi_length))
        self._atr_sma = _Sma(int(config.atr_min_sma_length))
        self._dmi_tr = _WilderAverage(int(config.dmi_length))
        self._dmi_plus = _WilderAverage(int(config.dmi_length))
        self._dmi_minus = _WilderAverage(int(config.dmi_length))
        self._adx = _WilderAverage(int(config.adx_smoothing))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr_val = self._atr.value
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and atr_val is not None:
            if self._bracket_exit(is_long, high, low, close, atr_val):
                # The close order is pending, so the source never entered on this bar.
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if signals is None or self._has_pending():
            return
        sell_call, sell_put = signals
        side = None
        if sell_call and not is_short:
            side = OrderSide.SELL
        elif sell_put and not is_long:
            side = OrderSide.BUY
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _bracket_exit(
        self,
        is_long: bool,
        high: float,
        low: float,
        close: float,
        atr_val: float,
    ) -> bool:
        sl = float(self.config.stop_loss_atr_mult) * atr_val
        tp = float(self.config.take_profit_atr_mult) * atr_val
        if is_long:
            return low <= close - sl or high >= close + tp
        return high >= close + sl or low <= close - tp

    def _bb_bands(self) -> tuple[float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        std = float(self.config.bb_std_dev)
        return basis - std * deviation, basis + std * deviation

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema50.update(close)
        self._ema200.update(close)
        self._rsi.update(close)
        self._closes.append(close)
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        atr_sma = self._atr_sma.update(atr_val) if atr_val is not None else None
        plus_dm = 0.0
        minus_dm = 0.0
        if self._prev_high is not None and self._prev_low is not None:
            up_move = high - self._prev_high
            down_move = self._prev_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        smoothed_tr = self._dmi_tr.update(tr)
        smoothed_plus = self._dmi_plus.update(plus_dm)
        smoothed_minus = self._dmi_minus.update(minus_dm)
        adx_val: float | None = None
        if smoothed_tr is not None and smoothed_plus is not None and smoothed_minus is not None:
            plus_di = 100.0 * smoothed_plus / smoothed_tr if smoothed_tr > 0.0 else 0.0
            minus_di = 100.0 * smoothed_minus / smoothed_tr if smoothed_tr > 0.0 else 0.0
            di_sum = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / di_sum if di_sum > 0.0 else 0.0
            adx_val = self._adx.update(dx)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        bands = self._bb_bands()
        if (
            self._ema50.value is None
            or self._ema200.value is None
            or not self._rsi.initialized
            or bands is None
            or atr_val is None
            or atr_sma is None
            or adx_val is None
        ):
            return None
        lower, upper = bands
        trend_bull = self._ema50.value > self._ema200.value
        trend_bear = self._ema50.value < self._ema200.value
        avoid_strong = adx_val > float(self.config.adx_trend_threshold)
        min_atr = atr_sma * float(self.config.atr_min_factor)
        rsi_val = self._rsi.value
        sell_call = (
            trend_bear
            and rsi_val > float(self.config.rsi_overbought)
            and close >= upper
            and not avoid_strong
            and atr_val > min_atr
        )
        sell_put = (
            trend_bull
            and rsi_val < float(self.config.rsi_oversold)
            and close <= lower
            and not avoid_strong
            and atr_val > min_atr
        )
        return sell_call, sell_put

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        args = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*args)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_high = self._prev_low = self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None

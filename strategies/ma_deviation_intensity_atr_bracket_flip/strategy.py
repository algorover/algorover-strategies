from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log, sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ma-deviation-intensity-atr-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class MaDeviationIntensityAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ma1_length: PositiveInt = 8
    ma2_length: PositiveInt = 33
    atr_length: PositiveInt = 2
    atr_stop_mult: PositiveFloat = 1.5
    atr_tp_mult: PositiveFloat = 2.5
    trailing_stop_rr: PositiveFloat = 2.0
    partial_profit_pct: PositiveFloat = 50.0
    trend_filter_enabled: bool = True
    trend_filter_sensitivity: PositiveInt = 8
    signal_intensity_min: float = 0.0
    signal_intensity_max: float = 1000.0
    pip_scale: PositiveFloat = 0.1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaDeviationIntensityAtrBracketFlip(Strategy):
    """Daily MA cross with pip intensity filter and ATR bracket exits.

    FMZ index 4122 (Multi-MA-Trend-Intensity-Trading-Strategy-A-Flexible-Smart-Trading-System-Based-on-MA-Deviation.md).
    Pine ``request.security(D)`` SMA cross plus optional trend filter, candle gate (default Any),
    and ATR stop/TP with partial and trail. Source ``period: 10m`` unsupported on Binance →
    ``1-HOUR-LAST-EXTERNAL``; lengths rescaled 10m→1h (50→8, 200→33, 14→2, 50→8).
    Review 2026-08-18: HTF MA crosses consumed on one signal bar only.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending; brackets are
    set only for a submitted entry. The partial take-profit stays reduce-only. The entry
    ATR is not recoverable after a restart, so a position without bracket state, or a
    net position without a strategy position record, is closed. Stop, target and trail
    exits latch until flat with nothing pending.
    """

    def __init__(self, config: MaDeviationIntensityAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ma1_length >= config.ma2_length:
            raise ValueError("ma1_length must be less than ma2_length")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._htf_closes: deque[float] = deque(maxlen=int(config.ma2_length))
        self._ma1 = 0.0
        self._ma2 = 0.0
        self._prev_ma1: float | None = None
        self._prev_ma2: float | None = None
        self._ma_cross_long = False
        self._ma_cross_short = False
        self._trend_sma_fast = SimpleMovingAverage(int(config.ma2_length))
        self._trend_sma_slow = SimpleMovingAverage(
            int(config.ma2_length) + int(config.trend_filter_sensitivity),
        )
        self._atr = AverageTrueRange(int(config.atr_length))
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._partial_target = 0.0
        self._trail_offset = 0.0
        self._trail_extreme: float | None = None
        self._trail_active = False
        self._partial_taken = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        long_sig, short_sig = self._advance_signal(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if risk_hit:
            self._clear_brackets()
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
            self._ma_cross_long = False
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)
            self._ma_cross_short = False

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._entry_price <= 0.0:
            # Restart without the entry ATR brackets: close rather than hold without a stop.
            return True
        return self._manage_exit(long=is_long, high=high, low=low)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(entry=price, long=side == OrderSide.BUY)

    def _advance_htf(self, close: float) -> None:
        prev_ma1 = self._prev_ma1
        prev_ma2 = self._prev_ma2
        self._htf_closes.append(close)
        length1 = int(self.config.ma1_length)
        length2 = int(self.config.ma2_length)
        if len(self._htf_closes) < length2:
            return
        closes = list(self._htf_closes)
        self._ma1 = sum(closes[-length1:]) / length1
        self._ma2 = sum(closes[-length2:]) / length2
        if prev_ma1 is not None and prev_ma2 is not None:
            self._ma_cross_long = _crossed_over(prev_ma1, prev_ma2, self._ma1, self._ma2)
            self._ma_cross_short = _crossed_under(prev_ma1, prev_ma2, self._ma1, self._ma2)
        self._prev_ma1 = self._ma1
        self._prev_ma2 = self._ma2

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._atr.update_raw(high, low, close)
        self._trend_sma_fast.update_raw(close)
        self._trend_sma_slow.update_raw(close)

        long_sig = short_sig = False
        if (
            trade
            and self._atr.initialized
            and self._trend_sma_fast.initialized
            and self._trend_sma_slow.initialized
            and len(self._htf_closes) >= int(self.config.ma2_length)
        ):
            pip = float(self.config.pip_scale)
            dist1 = abs(close - self._ma1) / pip
            dist2 = abs(close - self._ma2) / pip
            intensity = min(
                max(dist1 + dist2, float(self.config.signal_intensity_min)),
                float(self.config.signal_intensity_max),
            )
            trend_ok = True
            if self.config.trend_filter_enabled:
                trend_ok = float(self._trend_sma_fast.value) > float(self._trend_sma_slow.value)
            intensity_ok = intensity > float(self.config.signal_intensity_min)
            long_sig = self._ma_cross_long and trend_ok and intensity_ok
            short_sig = self._ma_cross_short and not trend_ok and intensity_ok
        if trade:
            # Pine ta.crossover/crossunder is one-bar; do not carry HTF crosses forward.
            self._ma_cross_long = False
            self._ma_cross_short = False

        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        stop_dist = float(self._atr.value) * float(self.config.atr_stop_mult)
        self._trail_offset = float(self.config.trailing_stop_rr) * stop_dist
        self._trail_extreme = None
        self._trail_active = False
        self._partial_taken = False
        self._entry_price = entry
        if long:
            self._stop_price = entry - stop_dist
            self._take_profit = entry + stop_dist * float(self.config.atr_tp_mult)
            self._partial_target = entry + stop_dist
        else:
            self._stop_price = entry + stop_dist
            self._take_profit = entry - stop_dist * float(self.config.atr_tp_mult)
            self._partial_target = entry - stop_dist

    def _manage_exit(self, *, long: bool, high: float, low: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        if long:
            if high >= self._take_profit:
                return True
            if not self._partial_taken and high >= self._partial_target:
                self._partial_taken = True
                self._reduce_half()
            if not self._trail_active and high >= self._entry_price + self._trail_offset:
                self._trail_active = True
                self._trail_extreme = high
            if self._trail_active:
                self._trail_extreme = max(self._trail_extreme or high, high)
                if low <= (self._trail_extreme or high) - self._trail_offset:
                    return True
            if low <= self._stop_price:
                return True
        else:
            if low <= self._take_profit:
                return True
            if not self._partial_taken and low <= self._partial_target:
                self._partial_taken = True
                self._reduce_half()
            if not self._trail_active and low <= self._entry_price - self._trail_offset:
                self._trail_active = True
                self._trail_extreme = low
            if self._trail_active:
                self._trail_extreme = min(self._trail_extreme or low, low)
                if high >= (self._trail_extreme or low) + self._trail_offset:
                    return True
            if high >= self._stop_price:
                return True
        return False

    def _reduce_half(self) -> None:
        # ``portfolio.net_position`` is a signed Decimal quantity, not a Position.
        net = float(self.portfolio.net_position(self.config.instrument_id))
        if net == 0.0:
            return
        qty = abs(net) * float(self.config.partial_profit_pct) / 100.0
        if qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)
        except (ValueError, AttributeError):
            return
        side = OrderSide.SELL if net > 0.0 else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._partial_target = 0.0
        self._trail_offset = 0.0
        self._trail_extreme = None
        self._trail_active = False
        self._partial_taken = False
        self._ma_cross_long = False
        self._ma_cross_short = False

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._htf_closes.clear()
        self._ma1 = 0.0
        self._ma2 = 0.0
        self._prev_ma1 = None
        self._prev_ma2 = None
        self._ma_cross_long = False
        self._ma_cross_short = False
        self._trend_sma_fast.reset()
        self._trend_sma_slow.reset()
        self._atr.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

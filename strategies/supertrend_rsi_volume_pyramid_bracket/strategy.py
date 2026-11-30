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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-rsi-volume-pyramid-bracket"


def bracket_exit_hit(
    side: int,
    high: float,
    low: float,
    bracket_side: int,
    stop_price: float,
    take_profit: float,
) -> bool:
    """Return whether a completed bar touched the bracket, or no bracket matches the position."""
    if side == 0:
        return False
    if bracket_side != side:
        # No recorded bracket for this position (e.g. after a restart): close it.
        return True
    if side > 0:
        return low <= stop_price or high >= take_profit
    return high >= stop_price or low <= take_profit


class _PineSupertrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        self.direction = direction
        return self.supertrend


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class SupertrendRsiVolumePyramidBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_atr_length: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 50.0
    rsi_oversold: PositiveFloat = 50.0
    max_pyramid_legs: PositiveInt = 3
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendRsiVolumePyramidBracket(Strategy):
    """Supertrend contrarian entries with RSI, volume confirm and pyramid brackets.

    FMZ index 4273 (Multi-Indicator-Intelligent-Pyramiding-Strategy.md). Long when
    Supertrend direction is down, RSI below oversold, bullish volume and rising
    volume; short mirrored on up-trend Supertrend. Supertrend stop and 1:1 take
    profit; pyramiding up to three legs. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Every leg (at most
    ``max_pyramid_legs`` per position, as in the source) is sized separately by the
    shared managed capital-fraction decision with the Runtime exposure snapshot,
    which counts the open legs and reserved opening orders; ``order_fraction`` per
    leg replaces the account-balance ``notional_fraction / max_pyramid_legs``.
    Reversals close reduce-only first and open only after ``on_position_closed``
    proves the account flat with nothing pending. Bracket stop/target touches and a
    position without a recorded bracket (e.g. after a restart) cancel open orders
    and latch reduce-only closes until flat.
    """

    def __init__(self, config: SupertrendRsiVolumePyramidBracketConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._st = _PineSupertrend(int(config.supertrend_atr_length), float(config.supertrend_factor))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_volume = 0.0
        self._leg_count = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = 1 if is_long else -1 if is_short else 0
        if side == 0 and not self._exit_pending:
            self._leg_count = 0
        exit_now = side != 0 and bracket_exit_hit(
            side, high, low, self._bracket_side, self._stop_price, self._take_profit_price,
        )
        if exit_now or self._exit_pending:
            if self._latch_exit(side != 0) or exit_now:
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        st_val = self._st.supertrend
        if st_val is None:
            return
        max_legs = int(self.config.max_pyramid_legs)
        if long_sig and (not is_long or self._leg_count < max_legs):
            if is_short:
                self._reverse(OrderSide.BUY, close, st_val)
                return
            self._enter_leg(OrderSide.BUY, close, st_val)
        elif short_sig and (not is_short or self._leg_count < max_legs):
            if is_long:
                self._reverse(OrderSide.SELL, close, st_val)
                return
            self._enter_leg(OrderSide.SELL, close, st_val)

    def _reverse(self, side: OrderSide, close: float, stop: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._leg_count = 0
        self._clear_brackets()
        self._deferred_entry = (side, close, stop)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, stop = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._enter_leg(side, close, stop)

    def _enter_leg(self, side: OrderSide, close: float, stop: float) -> None:
        """Submit one managed-size leg and move the shared bracket to it (source behavior)."""
        if not self._enter(side, close):
            return
        self._arm_brackets(long=side == OrderSide.BUY, entry=close, stop=stop)
        self._leg_count += 1

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._leg_count = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_brackets()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._st.update(high, low, close)
        self._rsi.update(close)
        long_sig = short_sig = False
        if trade and self._st.supertrend is not None and self._rsi.initialized:
            rising_vol = volume > self._prev_volume
            bullish_vol = close > open_
            bearish_vol = close < open_
            long_sig = (
                self._st.direction == -1
                and self._rsi.value < float(self.config.rsi_oversold)
                and bullish_vol
                and rising_vol
            )
            short_sig = (
                self._st.direction == 1
                and self._rsi.value > float(self.config.rsi_overbought)
                and bearish_vol
                and rising_vol
            )
        self._prev_volume = volume
        return long_sig, short_sig

    def _arm_brackets(self, *, long: bool, entry: float, stop: float) -> None:
        risk = abs(entry - stop)
        if long:
            self._stop_price = stop
            self._take_profit_price = entry + risk
            self._bracket_side = 1
        else:
            self._stop_price = stop
            self._take_profit_price = entry - risk
            self._bracket_side = -1

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        """Size one leg from the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_volume = 0.0
        self._leg_count = 0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

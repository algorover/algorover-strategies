from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineEma:
    """Calculate an EMA with the recursive seed behavior used by Pine Script."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None
        self.count = 0

    @property
    def initialized(self) -> bool:
        """Return whether enough observations cover the requested EMA period."""
        return self.count >= self.period

    def update(self, value: float) -> None:
        """Advance the recursive EMA by one source value."""
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        self.count += 1

    def reset(self) -> None:
        """Clear all accumulated EMA state."""
        self.value = None
        self.count = 0


class PineAtr:
    """Calculate Pine Script ATR as Wilder RMA of true range."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed_total = 0.0
        self._count = 0

    @property
    def initialized(self) -> bool:
        """Return whether the initial true-range average is available."""
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        """Advance ATR using one OHLC bar and Wilder smoothing after its seed."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        if self.value is None:
            self._seed_total += true_range
            self._count += 1
            if self._count == self.period:
                self.value = self._seed_total / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        """Clear all accumulated ATR state."""
        self.value = None
        self._previous_close = None
        self._seed_total = 0.0
        self._count = 0


@dataclass(frozen=True)
class SignalDecision:
    """Describe one bar-close action as an optional entry or close side."""

    entry_side: OrderSide | None = None
    close_side: OrderSide | None = None


def crossunder(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
    """Return Pine crossunder semantics for two current and previous values."""
    return current_left < current_right and previous_left >= previous_right


def decide_signal(
    *,
    close: float,
    trend_ema: float,
    bull_level: float,
    bear_level: float,
    previous_close: float,
    previous_bull_level: float,
    previous_bear_level: float,
) -> SignalDecision:
    """Return the exact entry or close action selected by the source branches."""
    bull_cross = crossunder(close, bear_level, previous_close, previous_bear_level)
    bear_cross = crossunder(bull_level, close, previous_bull_level, previous_close)

    if close > trend_ema:
        if bull_cross:
            return SignalDecision(entry_side=OrderSide.BUY)
        if bear_cross:
            return SignalDecision(close_side=OrderSide.BUY)
    elif close < trend_ema:
        if bear_cross:
            return SignalDecision(entry_side=OrderSide.SELL)
        if bull_cross:
            return SignalDecision(close_side=OrderSide.SELL)
    return SignalDecision()


class AtrTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the one-hour FMZ 428064 bar-close strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 26
    upper_atr_multiplier: PositiveFloat = 2.618
    lower_atr_multiplier: PositiveFloat = 2.386
    warmup_days: PositiveInt = 23


class AtrTrendFollowingStrategy(Strategy):
    """Trade the source ATR bands under its fixed 528-period trend regime."""

    TREND_EMA_PERIOD = 528

    def __init__(self, config: AtrTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.average_ema = PineEma(config.atr_period)
        self.trend_ema = PineEma(self.TREND_EMA_PERIOD)
        self.atr = PineAtr(config.atr_period)
        self._previous_close: float | None = None
        self._previous_bull_level: float | None = None
        self._previous_bear_level: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        decision = self._update_indicators(bar)
        if decision is None or self._has_pending_orders():
            return
        if decision.entry_side is not None:
            self._enter_or_reverse(decision.entry_side, bar.close.as_double())
        elif decision.close_side is not None:
            self._close_selected_side(decision.close_side)

    def _update_indicators(self, bar: Bar) -> SignalDecision | None:
        """Update bar-close state and return a decision after every warm-up is ready."""
        close = bar.close.as_double()
        self.average_ema.update(close)
        self.trend_ema.update(close)
        self.atr.update(bar.high.as_double(), bar.low.as_double(), close)

        decision: SignalDecision | None = None
        if self.average_ema.initialized and self.trend_ema.initialized and self.atr.initialized:
            assert self.average_ema.value is not None
            assert self.trend_ema.value is not None
            assert self.atr.value is not None
            bull_level = self.average_ema.value + self.atr.value * float(self.config.upper_atr_multiplier)
            bear_level = self.average_ema.value - self.atr.value * float(self.config.lower_atr_multiplier)
            if (
                self._previous_close is not None
                and self._previous_bull_level is not None
                and self._previous_bear_level is not None
            ):
                decision = decide_signal(
                    close=close,
                    trend_ema=self.trend_ema.value,
                    bull_level=bull_level,
                    bear_level=bear_level,
                    previous_close=self._previous_close,
                    previous_bull_level=self._previous_bull_level,
                    previous_bear_level=self._previous_bear_level,
                )
            self._previous_bull_level = bull_level
            self._previous_bear_level = bear_level
        self._previous_close = close
        return decision

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy has an open or in-flight order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_or_reverse(self, side: OrderSide, price: float) -> None:
        """Submit the source entry and reverse an opposite net position first."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            position = positions[0]
            already_selected = position.is_long if side == OrderSide.BUY else position.is_short
            if already_selected:
                return
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(side, price)

    def _close_selected_side(self, side: OrderSide) -> None:
        """Close only the source entry side named by the matching Pine close call."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        position = positions[0]
        selected = position.is_long if side == OrderSide.BUY else position.is_short
        if selected:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed market entry."""
        assert self.instrument is not None
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float):
        """Calculate and validate one exposure-increasing order."""
        assert self.instrument is not None
        current_equity, current_gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-trend-following-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-trend-following-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.average_ema.reset()
        self.trend_ema.reset()
        self.atr.reset()
        self._previous_close = None
        self._previous_bull_level = None
        self._previous_bear_level = None

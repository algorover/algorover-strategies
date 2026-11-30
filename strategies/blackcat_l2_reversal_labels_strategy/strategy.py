from __future__ import annotations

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
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    OrderSizingErrorCode,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineEma:
    """Calculate a Pine-style EMA using an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _ReversalSignalState:
    """Track prior MACD crossings used by Pine's shifted barssince expressions."""

    def __init__(self) -> None:
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._last_bullish_cross: tuple[float, float] | None = None
        self._last_bearish_cross: tuple[float, float] | None = None

    def update(self, *, close: float, macd: float, signal: float) -> tuple[bool, bool]:
        """Return bottom-zone and top-zone flags for the completed bar."""
        crossed_up = (
            self._previous_macd is not None
            and self._previous_signal is not None
            and macd > signal
            and self._previous_macd <= self._previous_signal
        )
        crossed_down = (
            self._previous_macd is not None
            and self._previous_signal is not None
            and macd < signal
            and self._previous_macd >= self._previous_signal
        )

        bottom_zone = False
        top_zone = False
        if crossed_up and self._last_bullish_cross is not None:
            previous_close, previous_macd = self._last_bullish_cross
            bottom_zone = previous_close > close and macd > previous_macd
        if crossed_down and self._last_bearish_cross is not None:
            previous_close, previous_macd = self._last_bearish_cross
            top_zone = previous_close < close and previous_macd > macd

        # Pine's [1] shift excludes the current crossing from the comparison.
        if crossed_up:
            self._last_bullish_cross = (close, macd)
        if crossed_down:
            self._last_bearish_cross = (close, macd)
        self._previous_macd = macd
        self._previous_signal = signal
        return bottom_zone, top_zone

    def reset(self) -> None:
        self._previous_macd = None
        self._previous_signal = None
        self._last_bullish_cross = None
        self._last_bearish_cross = None


class BlackcatL2ReversalLabelsStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the representable defaults of FMZ strategy 366430."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 6


class BlackcatL2ReversalLabelsStrategy(Strategy):
    """Reverse positions on second-level bullish and bearish MACD divergences."""

    def __init__(self, config: BlackcatL2ReversalLabelsStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._fast_ema = _PineEma(config.fast_length)
        self._slow_ema = _PineEma(config.slow_length)
        self._signal_ema = _PineEma(config.signal_length)
        self._signal_state = _ReversalSignalState()
        self._bars_in_position = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        """Update MACD state and optionally reverse after the completed bar."""
        close = bar.close.as_double()
        macd, signal = self._update_macd(close)
        if macd is None or signal is None:
            return
        bottom_zone, top_zone = self._signal_state.update(close=close, macd=macd, signal=signal)
        if not trade:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._bars_in_position = 0
        else:
            self._bars_in_position += 1
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                average = float(positions[0].avg_px_open)
                stopped = (
                    is_long
                    and close <= average * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                ) or (
                    is_short
                    and close >= average * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        if not (bottom_zone or top_zone):
            return

        if bottom_zone and not is_long:
            self._enter(
                OrderSide.BUY,
                close,
                close_quantity=self._open_quantity() if is_short else 0.0,
            )
        elif top_zone and not is_short:
            self._enter(
                OrderSide.SELL,
                close,
                close_quantity=self._open_quantity() if is_long else 0.0,
            )

    def _update_macd(self, close: float) -> tuple[float | None, float | None]:
        """Return the current Pine-compatible MACD and signal lines."""
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self._signal_ema.update(macd)
        return macd, signal

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _enter(self, side: OrderSide, price: float, *, close_quantity: float = 0.0) -> None:
        """Submit a managed target, retaining the single-order reversal topology."""
        quantity = self._qty(price, close_quantity=close_quantity)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _qty(self, price: float, *, close_quantity: float = 0.0):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            submitted_notional = decision.target_notional + (
                max(float(close_quantity), 0.0)
                * price
                * float(self.instrument.multiplier)
            )
            if (
                current_gross_exposure
                + reserved_open_order_exposure
                + submitted_notional
                > decision.maximum_notional
            ):
                raise OrderSizingError(
                    OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                    "netting reversal exceeds the managed exposure cap",
                    context={
                        "current_gross_exposure": current_gross_exposure,
                        "reserved_open_order_exposure": reserved_open_order_exposure,
                        "submitted_notional": submitted_notional,
                        "maximum_notional": decision.maximum_notional,
                    },
                )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + max(float(close_quantity), 0.0),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="blackcat-l2-reversal-labels-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="blackcat-l2-reversal-labels-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for indicator in (self._fast_ema, self._slow_ema):
            indicator.reset()
        self._signal_ema.reset()
        self._signal_state.reset()
        self._bars_in_position = 0

from __future__ import annotations

from collections import deque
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
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineMovingAverages:
    """Track Pine-compatible SMA and EMA values from one close series."""

    def __init__(self, sma_length: int, ema_length: int) -> None:
        self.sma_length = sma_length
        self.ema_alpha = 2.0 / (ema_length + 1.0)
        self._sma_values: deque[float] = deque(maxlen=sma_length)
        self._sma_sum = 0.0
        self.ema: float | None = None

    def update(self, close: float) -> tuple[float | None, float]:
        """Consume one close and return ``(sma, ema)`` for the current bar."""

        if len(self._sma_values) == self.sma_length:
            self._sma_sum -= self._sma_values[0]
        self._sma_values.append(close)
        self._sma_sum += close

        if self.ema is None:
            self.ema = close
        else:
            self.ema = self.ema_alpha * close + (1.0 - self.ema_alpha) * self.ema

        sma = None
        if len(self._sma_values) == self.sma_length:
            sma = self._sma_sum / self.sma_length
        return sma, self.ema

    def reset(self) -> None:
        """Clear all accumulated moving-average state."""

        self._sma_values.clear()
        self._sma_sum = 0.0
        self.ema = None


class BmsbBollingerSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ BMSB six-hour close-cross strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    ema_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 6


class BmsbBollingerSupertrendStrategy(Strategy):
    """Reverse on close crossings of the larger and smaller moving averages.

    A buy signal crosses above the larger of SMA and EMA. A sell signal crosses
    below the smaller average. Each signal closes an opposite position before
    entering the new side. The source has no fixed stop-loss or take-profit.
    """

    def __init__(self, config: BmsbBollingerSupertrendStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.averages = _PineMovingAverages(config.sma_length, config.ema_length)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        bounds = self._update_averages(close)
        if bounds is None:
            return
        upper, lower = bounds

        buy_signal, sell_signal = self._cross_signals(
            self._previous_close,
            self._previous_upper,
            self._previous_lower,
            close,
            upper,
            lower,
        )
        self._store_previous(close, upper, lower)

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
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
        else:
            self._bars_in_position = 0

        side = self._signal_side(buy_signal, sell_signal)
        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side, close)

    def _update_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        bounds = self._update_averages(close)
        if bounds is not None:
            self._store_previous(close, *bounds)

    def _update_averages(self, close: float) -> tuple[float, float] | None:
        """Return ``(upper, lower)`` once both source averages are available."""

        sma, ema = self.averages.update(close)
        if sma is None:
            return None
        return max(sma, ema), min(sma, ema)

    def _store_previous(self, close: float, upper: float, lower: float) -> None:
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower

    @staticmethod
    def _cross_signals(
        previous_close: float | None,
        previous_upper: float | None,
        previous_lower: float | None,
        close: float,
        upper: float,
        lower: float,
    ) -> tuple[bool, bool]:
        """Return ``(buy_signal, sell_signal)`` using Pine crossing rules."""

        if previous_close is None or previous_upper is None or previous_lower is None:
            return False, False
        buy_signal = previous_close <= previous_upper and close > upper
        sell_signal = previous_close >= previous_lower and close < lower
        return buy_signal, sell_signal

    @staticmethod
    def _signal_side(buy_signal: bool, sell_signal: bool) -> OrderSide | None:
        """Return the final source branch side, with the later sell branch winning."""

        if sell_signal:
            return OrderSide.SELL
        if buy_signal:
            return OrderSide.BUY
        return None

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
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
                current_equity=equity,
                current_gross_exposure=gross,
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
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bmsb-bollinger-supertrend-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="bmsb-bollinger-supertrend-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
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
        self.averages.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._bars_in_position = 0

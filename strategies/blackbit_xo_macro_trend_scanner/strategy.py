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
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BlackBitXoMacroTrendScannerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the behaviorally active FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 12
    slow_ema_period: PositiveInt = 25
    ema_filter_period: PositiveInt = 200
    macd_fast_period: PositiveInt = 26
    macd_slow_period: PositiveInt = 100
    macd_signal_period: PositiveInt = 9
    take_profit_pct: PositiveFloat = 0.3
    stop_loss_pct: PositiveFloat = 0.16
    warmup_days: PositiveInt = 14
    max_total_exposure_fraction: PositiveFloat = 0.001


class BlackBitXoMacroTrendScanner(Strategy):
    """Trade confirmed EMA crossovers filtered by EMA200 and MACD.

    The FMZ script calculates Stochastic RSI for display alerts only. Its order
    rules use the first fast/slow EMA crossover bar, MACD histogram direction,
    and the 200-period EMA filter. Risk exits use the source percentages from
    the entry reference price. If both risk levels occur in one bar, the stop
    is selected first as the deterministic adverse-path assumption.
    """

    def __init__(self, config: BlackBitXoMacroTrendScannerConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        self.instrument: Instrument | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._filter_ema: float | None = None
        self._macd_fast_ema: float | None = None
        self._macd_slow_ema: float | None = None
        self._macd_signal_ema: float | None = None
        self._previous_trend = 0
        self._entry_reference: float | None = None
        self._pending_direction: int = 0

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
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    @staticmethod
    def _next_ema(previous: float | None, value: float, period: int) -> float:
        """Return the Pine-compatible recursive EMA update."""
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def _update_indicators(self, close: float) -> float:
        self._fast_ema = self._next_ema(self._fast_ema, close, self.config.fast_ema_period)
        self._slow_ema = self._next_ema(self._slow_ema, close, self.config.slow_ema_period)
        self._filter_ema = self._next_ema(
            self._filter_ema,
            close,
            self.config.ema_filter_period,
        )
        self._macd_fast_ema = self._next_ema(
            self._macd_fast_ema,
            close,
            self.config.macd_fast_period,
        )
        self._macd_slow_ema = self._next_ema(
            self._macd_slow_ema,
            close,
            self.config.macd_slow_period,
        )
        macd = self._macd_fast_ema - self._macd_slow_ema
        self._macd_signal_ema = self._next_ema(
            self._macd_signal_ema,
            macd,
            self.config.macd_signal_period,
        )
        return macd - self._macd_signal_ema

    @staticmethod
    def _signal_direction(
        *,
        previous_trend: int,
        fast_ema: float,
        slow_ema: float,
        close: float,
        filter_ema: float,
        macd_histogram: float,
    ) -> int:
        """Return 1 for a source long signal, -1 for short, or 0."""
        trend = 1 if fast_ema > slow_ema else -1 if fast_ema < slow_ema else 0
        crossed_up = trend == 1 and previous_trend != 1
        crossed_down = trend == -1 and previous_trend != -1
        if crossed_up and macd_histogram > 0.0 and close > filter_ema:
            return 1
        if crossed_down and macd_histogram < 0.0 and close < filter_ema:
            return -1
        return 0

    @staticmethod
    def _risk_exit_direction(
        *,
        position_direction: int,
        entry_price: float,
        high: float,
        low: float,
        take_profit_pct: float,
        stop_loss_pct: float,
    ) -> int:
        """Return 1 for take profit, -1 for stop loss, or 0."""
        profit_fraction = take_profit_pct / 100.0
        loss_fraction = stop_loss_pct / 100.0
        if position_direction > 0:
            if low <= entry_price * (1.0 - loss_fraction):
                return -1
            if high >= entry_price * (1.0 + profit_fraction):
                return 1
        elif position_direction < 0:
            if high >= entry_price * (1.0 + loss_fraction):
                return -1
            if low <= entry_price * (1.0 - profit_fraction):
                return 1
        return 0

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if trade and self._pending_direction != 0:
            self._update_indicators(close)
            self._previous_trend = self._current_trend()
            if not self._has_pending() and self._position_direction() == 0:
                direction = self._pending_direction
                self._pending_direction = 0
                self._open_direction(direction, close)
            return

        if trade and self._apply_risk_exit(high=high, low=low):
            self._update_indicators(close)
            self._previous_trend = self._current_trend()
            return

        previous_trend = self._previous_trend
        histogram = self._update_indicators(close)
        trend = self._current_trend()
        direction = 0
        if trade:
            assert self._fast_ema is not None
            assert self._slow_ema is not None
            assert self._filter_ema is not None
            direction = self._signal_direction(
                previous_trend=previous_trend,
                fast_ema=self._fast_ema,
                slow_ema=self._slow_ema,
                close=close,
                filter_ema=self._filter_ema,
                macd_histogram=histogram,
            )
        self._previous_trend = trend

        if direction != 0 and not self._has_pending():
            self._apply_signal(direction, close)

    def _current_trend(self) -> int:
        if self._fast_ema is None or self._slow_ema is None:
            return 0
        return 1 if self._fast_ema > self._slow_ema else -1 if self._fast_ema < self._slow_ema else 0

    def _position_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _apply_risk_exit(self, *, high: float, low: float) -> bool:
        position_direction = self._position_direction()
        if position_direction == 0:
            self._entry_reference = None
            return False
        if self._entry_reference is None or self._has_pending():
            return False
        risk_exit = self._risk_exit_direction(
            position_direction=position_direction,
            entry_price=self._entry_reference,
            high=high,
            low=low,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
        )
        if risk_exit == 0:
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_reference = None
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _apply_signal(self, direction: int, price: float) -> None:
        position_direction = self._position_direction()
        if direction == position_direction:
            return
        if position_direction != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_reference = None
            self._pending_direction = direction
            return
        self._open_direction(direction, price)

    def _open_direction(self, direction: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._entry_reference = price

    def _quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="blackbit-xo-macro-trend-scanner",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="blackbit-xo-macro-trend-scanner",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._fast_ema = None
        self._slow_ema = None
        self._filter_ema = None
        self._macd_fast_ema = None
        self._macd_slow_ema = None
        self._macd_signal_ema = None
        self._previous_trend = 0
        self._entry_reference = None
        self._pending_direction = 0

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


@dataclass
class BacktestingIndicatorState:
    """Track the FMZ entry, fixed-stop, and close-based trailing-stop lifecycle."""

    last_signal: int = 0
    buy_price: float | None = None
    trail_active: bool = False
    trail_running: bool = False
    trail_trigger: float = 0.0
    trail_stop: float = 0.0

    def update(
        self,
        *,
        close: float,
        previous_close: float | None,
        fast_ema: float,
        previous_fast_ema: float | None,
        slow_ema: float,
        previous_slow_ema: float | None,
        trend_ema: float,
        stop_loss_pct: float,
        trail_arm_pct: float,
        trail_stop_pct: float,
    ) -> str | None:
        """Return LONG, SHORT, or None after applying one completed source bar."""
        crossed_up = (
            previous_fast_ema is not None
            and previous_slow_ema is not None
            and previous_fast_ema <= previous_slow_ema
            and fast_ema > slow_ema
        )
        buy_alert = crossed_up and close > trend_ema and self.last_signal != 1
        if buy_alert:
            self.last_signal = 1
            self.buy_price = close
            self.trail_trigger = close * (1.0 + trail_arm_pct)
            self.trail_active = False
            self.trail_running = True
            self.trail_stop = self.trail_trigger * (1.0 - trail_stop_pct)

        if self.buy_price is None:
            return "LONG" if buy_alert else None

        previous_trigger = self.trail_trigger
        crossed_trigger = (
            previous_close is not None
            and previous_close <= previous_trigger
            and close > previous_trigger
        )
        begin_trail = (
            self.trail_running
            and not self.trail_active
            and close > self.buy_price * (1.0 + trail_arm_pct)
            and crossed_trigger
        )
        if begin_trail:
            self.trail_trigger = close
            self.trail_active = True
            self.trail_stop = close * (1.0 - trail_stop_pct)

        if self.trail_active and close >= self.trail_trigger:
            self.trail_trigger = close
            self.trail_stop = close * (1.0 - trail_stop_pct)

        trailing_exit = (
            self.trail_active
            and previous_close is not None
            and previous_close >= self.trail_stop
            and close < self.trail_stop
        )
        fixed_stop = self.buy_price * (1.0 - stop_loss_pct)
        fixed_exit = (
            previous_close is not None
            and previous_close >= fixed_stop
            and close < fixed_stop
        )
        sell_alert = (trailing_exit or fixed_exit) and self.last_signal != -1
        if sell_alert:
            self.last_signal = -1
            self.trail_active = False
            self.trail_running = False
            return "SHORT"
        return "LONG" if buy_alert else None


class BacktestingIndicatorConfig(ManagedStrategyConfig, frozen=True):
    """FMZ 363797 inputs plus execution and historical warm-up controls."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: float = 0.035
    trail_arm_pct: float = 0.0065
    trail_stop_pct: float = 0.003
    ema1_period: PositiveInt = 14
    ema2_period: PositiveInt = 22
    ema3_period: PositiveInt = 200
    warmup_days: PositiveInt = 9
    trade_start_ns: PositiveInt = 1


class BacktestingIndicator(Strategy):
    """Migrate FMZ 363797 using completed one-hour closes and net-position reversals."""

    def __init__(self, config: BacktestingIndicatorConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.ema1 = ExponentialMovingAverage(config.ema1_period)
        self.ema2 = ExponentialMovingAverage(config.ema2_period)
        self.ema3 = ExponentialMovingAverage(config.ema3_period)
        self.signal_state = BacktestingIndicatorState()
        self.previous_close: float | None = None
        self.previous_ema1: float | None = None
        self.previous_ema2: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        previous_ema1 = self.ema1.value if self.previous_ema1 is not None else None
        previous_ema2 = self.ema2.value if self.previous_ema2 is not None else None
        self.ema1.update_raw(close)
        self.ema2.update_raw(close)
        self.ema3.update_raw(close)
        if (
            allow_orders
            and self.ema1.initialized
            and self.ema2.initialized
            and self.ema3.initialized
            and not self._has_pending_orders()
        ):
            signal = self.signal_state.update(
                close=close,
                previous_close=self.previous_close,
                fast_ema=self.ema1.value,
                previous_fast_ema=previous_ema1,
                slow_ema=self.ema2.value,
                previous_slow_ema=previous_ema2,
                trend_ema=self.ema3.value,
                stop_loss_pct=self.config.stop_loss_pct,
                trail_arm_pct=self.config.trail_arm_pct,
                trail_stop_pct=self.config.trail_stop_pct,
            )
            if signal is not None:
                self._enter(signal, close)
        self.previous_close = close
        self.previous_ema1 = self.ema1.value
        self.previous_ema2 = self.ema2.value

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, signal: str, price: float) -> None:
        """Submit a managed target, adding only the existing side to cross zero."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        reversing = (signal == "LONG" and is_short) or (signal == "SHORT" and is_long)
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
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            target_quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=target_quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
            existing_quantity = (
                abs(float(self.portfolio.net_position(self.config.instrument_id)))
                if reversing
                else 0.0
            )
            quantity = round_order_quantity(
                raw_quantity=target_quantity.as_double() + existing_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="backtesting-indicator",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="backtesting-indicator",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": target_quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "submitted_quantity": quantity.as_double(),
                "reversing": reversing,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema1.reset()
        self.ema2.reset()
        self.ema3.reset()
        self.signal_state = BacktestingIndicatorState()
        self.previous_close = None
        self.previous_ema1 = None
        self.previous_ema2 = None

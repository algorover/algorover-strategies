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


@dataclass(frozen=True)
class SourceBar:
    """Minimal source bar used by the deterministic signal state machine."""

    open: float
    high: float
    low: float
    close: float


class BrokenFractalSignals:
    """Reproduce Pine series updates and return BUY, SELL, or no signal."""

    def __init__(self, n: int = 2) -> None:
        if n not in (1, 2):
            raise ValueError("n must be 1 or 2")
        self.n = n
        self.fractal_counter = 0
        self.high_at_down_fractal = 0.0
        self.low_at_up_fractal = 0.0
        self._bars: list[SourceBar] = []
        self._previous_close: float | None = None

    def update(self, bar: SourceBar) -> str | None:
        """Update the source state at bar close and return the prioritized entry side."""
        previous_high_at_down = self.high_at_down_fractal
        self._bars.append(bar)
        if len(self._bars) > 5:
            self._bars.pop(0)

        if self._is_down_fractal():
            if self.fractal_counter > 0:
                self.fractal_counter = 0
            self.high_at_down_fractal = self._bars[-1 - self.n].high
            self.fractal_counter -= 1

        if self._is_up_fractal():
            if self.fractal_counter < 0:
                self.fractal_counter = 0
            self.low_at_up_fractal = self._bars[-1 - self.n].low
            self.fractal_counter += 1

        sell_signal = (
            self.fractal_counter < 0
            and bar.open > self.low_at_up_fractal
            and bar.close < self.low_at_up_fractal
        )
        buy_signal = (
            self.fractal_counter >= 1
            and self._previous_close is not None
            and bar.close > self.high_at_down_fractal
            and self._previous_close <= previous_high_at_down
        )
        self._previous_close = bar.close
        if buy_signal:
            return "BUY"
        if sell_signal:
            return "SELL"
        return None

    def _is_down_fractal(self) -> bool:
        required = 2 * self.n + 1
        if len(self._bars) < required:
            return False
        center = self._bars[-1 - self.n].high
        return all(
            self._bars[-1 - offset].high < center
            for offset in range(0, required)
            if offset != self.n
        )

    def _is_up_fractal(self) -> bool:
        required = 2 * self.n + 1
        if len(self._bars) < required:
            return False
        center = self._bars[-1 - self.n].low
        return all(
            self._bars[-1 - offset].low > center
            for offset in range(0, required)
            if offset != self.n
        )

    def reset(self) -> None:
        """Restore Pine variable defaults and discard buffered bars."""
        self.fractal_counter = 0
        self.high_at_down_fractal = 0.0
        self.low_at_up_fractal = 0.0
        self._bars.clear()
        self._previous_close = None


class BrokenFractalConfig(ManagedStrategyConfig, frozen=True):
    """FMZ 365695 configuration with the source numeric parameter unchanged."""

    instrument_id: InstrumentId
    bar_type: BarType
    n: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class BrokenFractal(Strategy):
    """Trade confirmed broken fractals and reverse on each opposite signal."""

    def __init__(self, config: BrokenFractalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signals = BrokenFractalSignals(config.n)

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
        signal = self.signals.update(
            SourceBar(
                open=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            ),
        )
        if not allow_orders:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._loss_exit_hit(
            bar.close.as_double(),
            is_long=is_long,
            is_short=is_short,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal is None or self._has_pending():
            return
        if signal == "BUY" and is_long:
            return
        if signal == "SELL" and is_short:
            return
        self._submit_entry(signal, bar.close.as_double())

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal: str, price: float) -> None:
        """Submit one netting order sized to close an opposite unit and open a new unit."""
        assert self.instrument is not None
        open_quantity = sum(
            position.quantity.as_double()
            for position in self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )
        if price <= 0.0:
            return
        quantity = self._qty(price, close_quantity=open_quantity)
        if quantity is None:
            return
        side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, close_quantity: float = 0.0):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            submitted_notional = decision.target_notional + max(close_quantity, 0.0) * price * multiplier
            if gross + reserved + submitted_notional > decision.maximum_notional:
                raise OrderSizingError(
                    OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                    "netting reversal exceeds the managed exposure cap",
                    context={
                        "current_gross_exposure": gross,
                        "reserved_open_order_exposure": reserved,
                        "submitted_notional": submitted_notional,
                        "maximum_notional": decision.maximum_notional,
                    },
                )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + max(close_quantity, 0.0),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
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
                strategy_slug="broken-fractal",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="broken-fractal",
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

    def _loss_exit_hit(self, price: float, *, is_long: bool, is_short: bool) -> bool:
        entry_price = self._average_entry_price()
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and price <= entry_price * (1.0 - stop_fraction)) or (
            is_short and price >= entry_price * (1.0 + stop_fraction)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()

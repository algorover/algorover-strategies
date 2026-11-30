from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "low-scanner-strategy-crypto"
HOUR_NS = 60 * 60 * 1_000_000_000
FOUR_HOURS_NS = 4 * HOUR_NS


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible WMA, or None before the window is complete."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def linear_regression(values: list[float], length: int) -> float | None:
    """Return Pine linreg at offset zero for the newest complete window."""
    if length < 2:
        raise ValueError("Linear regression length must be at least two")
    if len(values) < length:
        return None
    window = values[-length:]
    mean_x = (length - 1) / 2.0
    mean_y = sum(window) / length
    denominator = sum((index - mean_x) ** 2 for index in range(length))
    slope = sum((index - mean_x) * (value - mean_y) for index, value in enumerate(window)) / denominator
    return mean_y + slope * mean_x


def crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return the exact edge condition used by Pine crossover."""
    return left > right and previous_left <= previous_right


def pine_positive_round(value: float) -> int:
    """Round a non-negative value as Pine does when converting percent distance to ticks."""
    if value < 0.0:
        raise ValueError("Tick distance cannot be negative")
    return math.floor(value + 0.5)


class LowScannerSignal:
    """Aggregate 15-minute bars and emit the source's four-hour long entry edge."""

    def __init__(self, *, hma_length: int, hma_shift: int, linear_regression_length: int) -> None:
        if hma_length < 6:
            raise ValueError("HMA length must be at least six")
        if hma_shift < 1:
            raise ValueError("HMA shift must be positive")
        if linear_regression_length < 2:
            raise ValueError("Linear regression length must be at least two")
        self.hma_length = hma_length
        self.hma_shift = hma_shift
        self.linear_regression_length = linear_regression_length
        self.hourly_closes: deque[float] = deque(maxlen=hma_length * 3)
        self.hourly_hma3_inner: deque[float] = deque(maxlen=max(1, hma_length // 2))
        self.hourly_hma3: deque[float | None] = deque(maxlen=hma_shift + 2)
        self.four_hour_closes: deque[float] = deque(maxlen=linear_regression_length + 1)
        self.previous_linear: float | None = None
        self.previous_shifted_hma: float | None = None
        self._hour_close: float | None = None
        self._four_hour_open: float | None = None
        self._four_hour_close: float | None = None
        self.last_four_hour_open: float | None = None

    def update(self, *, ts_event: int, open_price: float, close: float) -> bool:
        """Return true only when a completed four-hour bar creates a new long signal."""
        self._hour_close = close
        if self._four_hour_open is None:
            self._four_hour_open = open_price
        self._four_hour_close = close
        if ts_event % HOUR_NS == 0:
            self._finish_hour()
            self._hour_close = None
        if ts_event % FOUR_HOURS_NS != 0:
            return False
        self.last_four_hour_open = self._four_hour_open
        self._four_hour_open = None
        self._four_hour_close = None
        return self._finish_four_hour(close)

    def _finish_hour(self) -> None:
        """Store the latest hourly close and the source's custom HMA3 value."""
        if self._hour_close is None:
            return
        self.hourly_closes.append(self._hour_close)
        values = list(self.hourly_closes)
        half_length = max(1, self.hma_length // 2)
        inner = None
        third = weighted_moving_average(values, max(1, half_length // 3))
        half = weighted_moving_average(values, max(1, half_length // 2))
        full = weighted_moving_average(values, half_length)
        if third is not None and half is not None and full is not None:
            inner = third * 3.0 - half - full
        if inner is None:
            self.hourly_hma3.append(None)
            return
        self.hourly_hma3_inner.append(inner)
        self.hourly_hma3.append(weighted_moving_average(list(self.hourly_hma3_inner), half_length))

    def _finish_four_hour(self, close: float) -> bool:
        """Compare four-hour linreg with the shifted last hourly HMA3 sample."""
        self.four_hour_closes.append(close)
        current_linear = linear_regression(list(self.four_hour_closes), self.linear_regression_length)
        shifted_index = -(self.hma_shift + 1)
        current_hma = self.hourly_hma3[shifted_index] if len(self.hourly_hma3) > self.hma_shift else None
        signal = False
        if (
            current_linear is not None
            and current_hma is not None
            and self.previous_linear is not None
            and self.previous_shifted_hma is not None
        ):
            signal = crossed_above(
                self.previous_linear,
                self.previous_shifted_hma,
                current_linear,
                current_hma,
            )
        self.previous_linear = current_linear
        self.previous_shifted_hma = current_hma
        return signal


class LowScannerStrategyCryptoConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Execution configuration for FMZ 366538."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    hma_length: PositiveInt = 24
    hma_shift: PositiveInt = 1
    linear_regression_length: PositiveInt = 25
    # On the four-hour source chart, both oscillator lengths evaluate below one.
    # Pine therefore keeps that optional zx crossover undefined; the inputs remain for source parity.
    volume_wma_minutes: PositiveInt = 10
    volume_ema_minutes: PositiveInt = 1
    stop_loss_percent: PositiveFloat = 10.0
    exit_one_percent: PositiveFloat = 25.0
    exit_two_percent: PositiveFloat = 25.0
    exit_three_percent: PositiveFloat = 25.0
    take_profit_one_percent: PositiveFloat = 1.0
    take_profit_two_percent: PositiveFloat = 2.0
    take_profit_three_percent: PositiveFloat = 3.0
    take_profit_four_percent: PositiveFloat = 5.0
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class LowScannerStrategyCrypto(Strategy):
    """Run the long-only MTF scanner and four independent partial exits from FMZ 366538.

    Managed runtime contract: the entry is sized by the shared capital-fraction decision
    against the Runtime exposure snapshot at the source four-hour open price. Each fill
    of the position receives four reduce-only TP-limit / SL-stop-market pairs from the
    actual ``avg_px_open``; the last tranche covers the rounding remainder so the whole
    position is protected. After a restart, an open long with no open strategy orders
    has its exits rebuilt from the cached ``avg_px_open`` and current quantity; a net
    position without a strategy position record is closed reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, remainder-covering last
    tranche, restart exit rebuild.
    """

    def __init__(self, config: LowScannerStrategyCryptoConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.1, 100)")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.exit_one_percent + config.exit_two_percent + config.exit_three_percent >= 100.0:
            raise ValueError("the first three exit percentages must total less than 100")
        self.instrument: Instrument | None = None
        self.signal = LowScannerSignal(
            hma_length=config.hma_length,
            hma_shift=config.hma_shift,
            linear_regression_length=config.linear_regression_length,
        )
        self.exit_pairs: dict[ClientOrderId, ClientOrderId] = {}
        self.pending_entry = False
        self.entry_order_id: ClientOrderId | None = None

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
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        entry = self.signal.update(
            ts_event=bar.ts_event,
            open_price=bar.open.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self.pending_entry and not self._has_open_orders():
            self._restore_protection()
            return
        if not entry or self.pending_entry:
            return
        if is_long or self._has_open_orders():
            return
        if self.signal.last_four_hour_open is not None:
            self._submit_entry(self.signal.last_four_hour_open)

    def _has_open_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _restore_protection(self) -> None:
        """Restart path: rebuild exits from the cached position, or close if unrecorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.exit_pairs.clear()
        self._submit_exits(float(positions[0].avg_px_open), float(positions[0].quantity))

    def _submit_entry(self, signal_bar_open: float) -> None:
        """Size the entry through the managed decision at the source four-hour open."""
        assert self.instrument is not None
        quantity = self._qty(signal_bar_open)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.pending_entry = True
        self.entry_order_id = order.client_order_id
        self.submit_order(order)

    def on_order_denied(self, event) -> None:
        self._release_entry(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        self._release_entry(event.client_order_id)

    def _release_entry(self, client_order_id) -> None:
        if client_order_id == self.entry_order_id:
            self.pending_entry = False
            self.entry_order_id = None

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

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        self.pending_entry = False
        self.entry_order_id = None
        self._submit_exits(event.avg_px_open, event.quantity.as_double())

    def _submit_exits(self, entry_price: float, total_quantity: float) -> None:
        """Create four TP/SL pairs; each fill cancels only its matching sibling.

        The last tranche takes the remainder after rounding so the full quantity is covered.
        """
        assert self.instrument is not None
        percentages = [
            self.config.exit_one_percent,
            self.config.exit_two_percent,
            self.config.exit_three_percent,
            100.0 - self.config.exit_one_percent - self.config.exit_two_percent - self.config.exit_three_percent,
        ]
        targets = [
            self.config.take_profit_one_percent,
            self.config.take_profit_two_percent,
            self.config.take_profit_three_percent,
            self.config.take_profit_four_percent,
        ]
        tick = self.instrument.price_increment.as_double()
        stop_ticks = pine_positive_round(self.config.stop_loss_percent / 100.0 * entry_price / tick)
        stop_price = self.instrument.make_price(entry_price - stop_ticks * tick)
        covered = 0.0
        for index, (quantity_percent, target_percent) in enumerate(zip(percentages, targets, strict=True), start=1):
            raw = total_quantity * quantity_percent / 100.0
            if index == len(percentages):
                raw = total_quantity - covered
            try:
                quantity = self.instrument.make_qty(raw, round_down=True)
                if quantity.as_double() <= 0.0:
                    raise ValueError("zero exit quantity")
            except ValueError:
                self.log.warning(f"Exit {index} quantity is below the instrument minimum")
                continue
            target_ticks = pine_positive_round(target_percent / 100.0 * entry_price / tick)
            target_price = self.instrument.make_price(entry_price + target_ticks * tick)
            take_profit = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                price=target_price,
                reduce_only=True,
                post_only=False,
                tags=[f"EXIT-{index}-TP"],
            )
            stop_loss = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                trigger_price=stop_price,
                reduce_only=True,
                tags=[f"EXIT-{index}-SL"],
            )
            covered += quantity.as_double()
            self.exit_pairs[take_profit.client_order_id] = stop_loss.client_order_id
            self.exit_pairs[stop_loss.client_order_id] = take_profit.client_order_id
            self.submit_order(take_profit)
            self.submit_order(stop_loss)

    def on_order_filled(self, event: OrderFilled) -> None:
        sibling_id = self.exit_pairs.pop(event.client_order_id, None)
        if sibling_id is None:
            return
        self.exit_pairs.pop(sibling_id, None)
        sibling = self.cache.order(sibling_id)
        if sibling is not None and sibling.is_open:
            self.cancel_order(sibling)

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id == self.config.instrument_id:
            self.pending_entry = False
            self.entry_order_id = None
            self.exit_pairs.clear()
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

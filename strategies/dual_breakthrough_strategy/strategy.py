from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-breakthrough-strategy"


ExitMode = Literal["none", "percent", "price"]


def breakthrough_signal(
    current_open: float,
    current_close: float,
    previous_low: float,
    previous_high: float,
    two_bars_ago_open: float,
    two_bars_ago_close: float,
    two_bars_ago_low: float,
    two_bars_ago_high: float,
) -> int:
    """Return 1 for a bull pattern, -1 for a bear pattern, or 0."""
    bull = (
        current_close > current_open
        and current_close > max(two_bars_ago_close, two_bars_ago_open)
        and previous_low < two_bars_ago_low
        and previous_high < two_bars_ago_high
    )
    bear = (
        current_close < current_open
        and current_close < min(two_bars_ago_close, two_bars_ago_open)
        and previous_low > two_bars_ago_low
        and previous_high > two_bars_ago_high
    )
    if bull:
        return 1
    if bear:
        return -1
    return 0


def exit_prices(
    entry_price: float,
    side: int,
    stop_loss_mode: ExitMode,
    stop_loss_percent: float,
    stop_loss_price: float,
    take_profit_mode: ExitMode,
    take_profit_percent: float,
    take_profit_price: float,
) -> tuple[float | None, float | None]:
    """Return the fixed stop and take-profit prices for an entry."""
    stop: float | None = None
    target: float | None = None
    if stop_loss_mode == "percent":
        stop = entry_price * (1.0 - side * stop_loss_percent / 100.0)
    elif stop_loss_mode == "price":
        stop = entry_price - side * stop_loss_price
    if take_profit_mode == "percent":
        target = entry_price * (1.0 + side * take_profit_percent / 100.0)
    elif take_profit_mode == "price":
        target = entry_price + side * take_profit_price
    return stop, target


class DualBreakthroughStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ trading inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_mode: ExitMode = "none"
    stop_loss_percent: PositiveFloat = 3.0
    stop_loss_price: PositiveFloat = 30.0
    take_profit_mode: ExitMode = "none"
    take_profit_percent: PositiveFloat = 3.0
    take_profit_price: PositiveFloat = 30.0
    risk_stop_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00009


class DualBreakthroughStrategy(Strategy):
    """Trade the FMZ two-bar directional breakthrough pattern on bar close.

    Strategy Refactor V3 (2026-09-25): openings are sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``contracts`` quantity). A reversal no longer adds the open quantity to one order: it
    closes the open position reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. The source's optional
    percent/price stop and take-profit are kept; the added always-on ``risk_stop_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending.
    """

    def __init__(self, config: DualBreakthroughStrategyConfig) -> None:
        super().__init__(config)
        if config.stop_loss_mode not in ("none", "percent", "price"):
            raise ValueError("Unsupported stop loss mode")
        if config.take_profit_mode not in ("none", "percent", "price"):
            raise ValueError("Unsupported take profit mode")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.risk_stop_pct < 100.0:
            raise ValueError("risk_stop_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=2)
        self._entry_price: float | None = None
        self._entry_side = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if len(self._bars) < 2:
            self._bars.append(bar)
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            self._entry_price = None
            self._entry_side = 0
            self._bars.append(bar)
            return
        if self._has_pending():
            self._bars.append(bar)
            return

        if self._exit_triggered(bar):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None
            self._entry_side = 0
            self._bars.append(bar)
            return

        previous = self._bars[-1]
        two_bars_ago = self._bars[-2]
        signal = breakthrough_signal(
            current_open=bar.open.as_double(),
            current_close=bar.close.as_double(),
            previous_low=previous.low.as_double(),
            previous_high=previous.high.as_double(),
            two_bars_ago_open=two_bars_ago.open.as_double(),
            two_bars_ago_close=two_bars_ago.close.as_double(),
            two_bars_ago_low=two_bars_ago.low.as_double(),
            two_bars_ago_high=two_bars_ago.high.as_double(),
        )
        if signal > 0 and not self.portfolio.is_net_long(self.config.instrument_id):
            self._open(OrderSide.BUY, bar.close.as_double())
        elif signal < 0 and not self.portfolio.is_net_short(self.config.instrument_id):
            self._open(OrderSide.SELL, bar.close.as_double())
        self._bars.append(bar)

    def _exit_triggered(self, bar: Bar) -> bool:
        if self._entry_price is None or self._entry_side == 0:
            return False
        stop, target = exit_prices(
            entry_price=self._entry_price,
            side=self._entry_side,
            stop_loss_mode=self.config.stop_loss_mode,
            stop_loss_percent=float(self.config.stop_loss_percent),
            stop_loss_price=float(self.config.stop_loss_price),
            take_profit_mode=self.config.take_profit_mode,
            take_profit_percent=float(self.config.take_profit_percent),
            take_profit_price=float(self.config.take_profit_price),
        )
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._entry_side > 0:
            return (stop is not None and low <= stop) or (target is not None and high >= target)
        return (stop is not None and high >= stop) or (target is not None and low <= target)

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
        # The source exit levels are anchored to the signal bar close.
        self._entry_price = price
        self._entry_side = 1 if side == OrderSide.BUY else -1

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.risk_stop_pct)
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._entry_price = None
        self._entry_side = 0
        self._exit_pending = False
        self._deferred_entry = None

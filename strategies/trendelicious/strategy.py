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


STRATEGY_SLUG = "trendelicious"

PRICE_SOURCES = frozenset({"hl2", "high", "low", "open", "close", "hlc3", "hlcc4", "ohlc4"})


class TrendeliciousConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 30
    price_source: str = "hl2"
    aggressive_mode: bool = False
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TrendeliciousSignal:
    """Reproduce the stateful Pine trend calculation without trading dependencies."""

    def __init__(self, length: int, price_source: str, aggressive_mode: bool) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if price_source not in PRICE_SOURCES:
            raise ValueError(f"Unsupported price_source: {price_source}")
        self.length = length
        self.price_source = price_source
        self.aggressive_mode = aggressive_mode
        self.is_uptrend = False
        self._prices: deque[float] = deque(maxlen=length + 6)
        self._midpoints: deque[float] = deque(maxlen=7)
        self._changes: deque[float | None] = deque(maxlen=4)

    def update(self, open_: float, high: float, low: float, close: float) -> tuple[float | None, bool]:
        """Return ``(rolling_midpoint, is_uptrend)`` after consuming one completed bar."""
        price = self._select_price(open_, high, low, close)
        self._prices.append(price)
        if len(self._prices) < self.length:
            return None, self.is_uptrend

        window = list(self._prices)[-self.length :]
        midpoint = (max(window) + min(window)) / 2.0
        previous_midpoint = self._midpoints[-1] if self._midpoints else None
        change = midpoint - previous_midpoint if previous_midpoint is not None else None
        self._midpoints.append(midpoint)
        self._changes.append(change)

        price_over_midpoint = False
        price_under_midpoint = False
        if len(self._midpoints) >= 2 and len(self._prices) >= 2:
            previous_price = self._prices[-2]
            previous_line = self._midpoints[-2]
            price_over_midpoint = price > midpoint and previous_price <= previous_line
            price_under_midpoint = price < midpoint and previous_price >= previous_line

        rising_price = len(self._prices) >= 6 and price > max(list(self._prices)[-6:-1])
        falling_price = len(self._prices) >= 6 and price < min(list(self._prices)[-6:-1])
        rising_midpoint = len(self._midpoints) >= 6 and midpoint > max(list(self._midpoints)[-6:-1])
        falling_midpoint = len(self._midpoints) >= 6 and midpoint < min(list(self._midpoints)[-6:-1])

        uptrend_condition_1 = self._sustained_change(price, midpoint, upward=True)
        downtrend_condition_1 = self._sustained_change(price, midpoint, upward=False)
        midpoint_flat = change == 0.0
        uptrend_condition_2 = (
            (price_over_midpoint or rising_price) and midpoint_flat and self.aggressive_mode
        )
        downtrend_condition_2 = (
            (price_under_midpoint or falling_price) and midpoint_flat and self.aggressive_mode
        )
        uptrend_condition_3 = rising_price and falling_midpoint and self.aggressive_mode
        downtrend_condition_3 = falling_price and rising_midpoint and self.aggressive_mode

        if uptrend_condition_1 or uptrend_condition_2 or uptrend_condition_3:
            self.is_uptrend = True
        elif downtrend_condition_1 or downtrend_condition_2 or downtrend_condition_3:
            self.is_uptrend = False
        return midpoint, self.is_uptrend

    def _sustained_change(self, price: float, midpoint: float, upward: bool) -> bool:
        if len(self._changes) < 4 or any(change is None for change in self._changes):
            return False
        current, previous, two_bars_ago, three_bars_ago = reversed(self._changes)
        assert current is not None
        assert previous is not None
        assert two_bars_ago is not None
        assert three_bars_ago is not None
        if upward:
            current_ok = current > 0.0 or (current == 0.0 and self.aggressive_mode)
            previous_ok = previous > 0.0 or (previous == 0.0 and self.aggressive_mode)
            return (
                price > midpoint
                and current_ok
                and previous_ok
                and two_bars_ago >= 0.0
                and three_bars_ago >= 0.0
            )
        current_ok = current < 0.0 or (current == 0.0 and self.aggressive_mode)
        previous_ok = previous < 0.0 or (previous == 0.0 and self.aggressive_mode)
        return (
            price < midpoint
            and current_ok
            and previous_ok
            and two_bars_ago <= 0.0
            and three_bars_ago <= 0.0
        )

    def _select_price(self, open_: float, high: float, low: float, close: float) -> float:
        if self.price_source == "high":
            return high
        if self.price_source == "low":
            return low
        if self.price_source == "open":
            return open_
        if self.price_source == "close":
            return close
        if self.price_source == "hlc3":
            return (high + low + close) / 3.0
        if self.price_source == "hlcc4":
            return (high + low + close + close) / 4.0
        if self.price_source == "ohlc4":
            return (open_ + high + low + close) / 4.0
        return (high + low) / 2.0

    def reset(self) -> None:
        self.is_uptrend = False
        self._prices.clear()
        self._midpoints.clear()
        self._changes.clear()


class Trendelicious(Strategy):
    """FMZ 363793 long-short trend strategy using a rolling price midpoint.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 1.0 maps to ``leverage x order_fraction`` at
    venue leverage 1, so new entries are rejected while current equity is below
    initial capital). The source has no loss exit; the added ``stop_loss_pct`` (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry (``avg_px_open``), then latches (cancel orders, keep closing)
    until flat with nothing pending; a position without a strategy record is closed the
    same way. A flip closes first and opens the new side only after
    ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: TrendeliciousConfig) -> None:
        super().__init__(config)
        if config.price_source not in PRICE_SOURCES:
            raise ValueError(f"Unsupported price_source: {config.price_source}")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._signal = TrendeliciousSignal(
            length=int(config.length),
            price_source=config.price_source,
            aggressive_mode=config.aggressive_mode,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        _, is_uptrend = self._update_signal(bar)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        price = bar.close.as_double()
        if is_uptrend and not is_long:
            self._stage(OrderSide.BUY, price, opposite_open=is_short)
        elif not is_uptrend and not is_short:
            self._stage(OrderSide.SELL, price, opposite_open=is_long)

    def _update_signal(self, bar: Bar) -> tuple[float | None, bool]:
        """Return the current midpoint and direction after updating from ``bar``."""
        return self._signal.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def on_reset(self) -> None:
        self._signal.reset()
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pine_round(value: float) -> int:
    """Return Pine v2 rounding for the non-negative lengths used here."""
    return math.floor(value + 0.5)


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible WMA once a complete window is available."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


@dataclass(frozen=True)
class MomentumDecision:
    """Describe one completed-bar decision as optional close and entry sides."""

    close_side: str | None = None
    entry_side: str | None = None


class MomentumHullSignal:
    """Reproduce the FMZ Hull-style WMA momentum conditions on OHLC4 bars."""

    def __init__(self, hull_length: int) -> None:
        if hull_length < 2:
            raise ValueError("Hull length must be at least two")
        self.hull_length = hull_length
        self.half_length = pine_round(hull_length / 2.0)
        self.sqrt_length = pine_round(math.sqrt(hull_length))
        self.prices: deque[float] = deque(maxlen=hull_length)
        self.differences: deque[float] = deque(maxlen=self.sqrt_length)
        self.momentum: deque[float] = deque(maxlen=3)

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        position_side: str,
    ) -> MomentumDecision:
        """Return the source decision for a completed bar and current net side."""
        if position_side not in {"FLAT", "LONG", "SHORT"}:
            raise ValueError(f"Unsupported position side: {position_side}")
        price = (open_price + high + low + close) / 4.0
        previous_price = self.prices[-1] if self.prices else None
        self.prices.append(price)

        fast = weighted_moving_average(list(self.prices), self.half_length)
        slow = weighted_moving_average(list(self.prices), self.hull_length)
        if fast is None or slow is None:
            return MomentumDecision()
        self.differences.append(2.0 * fast - slow)
        current = weighted_moving_average(list(self.differences), self.sqrt_length)
        if current is None:
            return MomentumDecision()
        self.momentum.append(current)
        if previous_price is None or len(self.momentum) < 3:
            return MomentumDecision()

        prior = self.momentum[-2]
        two_bars_ago = self.momentum[-3]
        price_up = price > previous_price
        price_down = price < previous_price
        momentum_up = current > prior and current > two_bars_ago
        momentum_down = current < prior and current < two_bars_ago

        # Pine evaluates opentrades before close orders fill, so exits never reverse on the same bar.
        if position_side == "LONG" and price_down and current < two_bars_ago:
            return MomentumDecision(close_side="LONG")
        if position_side == "SHORT" and price_up and current > two_bars_ago:
            return MomentumDecision(close_side="SHORT")
        if position_side == "FLAT" and price_up and momentum_up:
            return MomentumDecision(entry_side="LONG")
        if position_side == "FLAT" and price_down and momentum_down:
            return MomentumDecision(entry_side="SHORT")
        return MomentumDecision()


STRATEGY_SLUG = "momentum-double-moving-average-strategy"


class MomentumDoubleMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 432419 bar and position-sizing configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    hull_length: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 101
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class MomentumDoubleMovingAverageStrategy(Strategy):
    """Trade both directions from FMZ 432419 completed daily-bar momentum.

    Strategy Refactor V3: the source 20-percent-of-equity sizing is replaced by
    the shared managed capital-fraction decision with the Runtime exposure
    snapshot (legacy ``equity_percent`` 20 maps to ``order_fraction`` 0.2 at venue
    leverage 1). An added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending. A net position without a strategy position record
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch; ``equity_percent`` removed.
    """

    def __init__(self, config: MomentumDoubleMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if config.hull_length < 2:
            raise ValueError("hull_length must be at least two")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = MomentumHullSignal(config.hull_length)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _position_side(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        decision = self.signal.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            position_side=self._position_side() if allow_orders else "FLAT",
        )
        if allow_orders:
            self._trade(bar, decision)

    def _trade(self, bar: Bar, decision: MomentumDecision) -> None:
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending_orders():
            return
        if decision.close_side is not None:
            self.close_all_positions(instrument_id, reduce_only=True)
        elif decision.entry_side is not None and not in_position:
            self._enter(decision.entry_side, bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: str, close_price: float) -> None:
        """Submit the source's market entry with managed sizing."""
        quantity = self._quantity(close_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = MomentumHullSignal(self.config.hull_length)
        self._exit_pending = False

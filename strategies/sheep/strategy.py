from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.sheep.scoring import build_thesis
from strategies.sheep.scoring import stack_intact


STRATEGY_SLUG = "sheep"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False

class SheepConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Long-only triple-EMA stack follower adapted from Senpi's Sheep strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bar_15m_spec: str = "15-MINUTE-LAST-INTERNAL"
    bar_1h_spec: str = "1-HOUR-LAST-INTERNAL"
    bar_4h_spec: str = "4-HOUR-LAST-INTERNAL"
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    min_stacked_frames: PositiveInt = 3
    min_score: PositiveFloat = 4.0
    allow_short: bool = False
    hard_timeout_hours: PositiveInt = 72
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class Sheep(Strategy):
    """Triple-timeframe EMA stack trend follower ported from Senpi's Sheep basket.

    Enters long only when fast EMA exceeds slow EMA on 15-minute, 1-hour, and
    4-hour bars simultaneously. Smart Money bonuses are omitted (Tier B). Positions
    exit when the stack breaks or after a hard timeout.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; an added ``stop_loss_pct`` from
    the average fill, checked on completed 15-minute bars, latches reduce-only
    closes.
    """

    def __init__(self, config: SheepConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.bar_15m_type, self.composite_15m_type = self._resolve_bar_type(config.bar_15m_spec)
        self.bar_1h_type, self.composite_1h_type = self._resolve_bar_type(config.bar_1h_spec)
        self.bar_4h_type, self.composite_4h_type = self._resolve_bar_type(config.bar_4h_spec)
        history = max(config.ema_slow + 5, 30)
        self._closes_15m: deque[float] = deque(maxlen=history)
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._entry_ns: int | None = None
        self._exit_pending = False
        self._pending_reversal = 0

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def _scoring_inputs(self) -> dict[str, float | int]:
        return {
            "ema_fast": self.config.ema_fast,
            "ema_slow": self.config.ema_slow,
            "min_stacked_frames": self.config.min_stacked_frames,
            "min_score": self.config.min_score,
        }

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated_types: list[BarType] = []

        if self.composite_15m_type is None:
            self.request_bars(self.bar_15m_type, start=start)
            self.subscribe_bars(self.bar_15m_type)
        else:
            aggregated_types.append(self.composite_15m_type)
            self.subscribe_bars(self.composite_15m_type)

        if self.composite_1h_type is None:
            self.request_bars(self.bar_1h_type, start=start)
            self.subscribe_bars(self.bar_1h_type)
        elif self.composite_1h_type not in aggregated_types:
            aggregated_types.append(self.composite_1h_type)
            self.subscribe_bars(self.composite_1h_type)

        if self.composite_4h_type is None:
            self.request_bars(self.bar_4h_type, start=start)
            self.subscribe_bars(self.bar_4h_type)
        elif self.composite_4h_type not in aggregated_types:
            aggregated_types.append(self.composite_4h_type)
            self.subscribe_bars(self.composite_4h_type)

        if aggregated_types:
            self.request_aggregated_bars(aggregated_types, start=start)

    def _is_15m_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.bar_15m_type:
            return True
        return self.composite_15m_type is not None and bar.bar_type == self.composite_15m_type

    def _is_1h_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.bar_1h_type:
            return True
        return self.composite_1h_type is not None and bar.bar_type == self.composite_1h_type

    def _is_4h_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.bar_4h_type:
            return True
        return self.composite_4h_type is not None and bar.bar_type == self.composite_4h_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_1h_bar(bar) or self._is_4h_bar(bar):
            self._append_bar(bar)
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._maybe_exit_on_stack(bar)
            return

        if not self._is_15m_bar(bar):
            return

        self._append_bar(bar)
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if len(self._closes_4h) < self.config.ema_slow:
            return
        if self._has_pending():
            return

        if self._should_hard_exit(bar):
            self._close_position()
            return

        inputs = self._scoring_inputs()
        closes_15m = list(self._closes_15m)
        closes_1h = list(self._closes_1h)
        closes_4h = list(self._closes_4h)

        if self.portfolio.is_net_long(self.config.instrument_id):
            if not stack_intact(closes_15m, closes_1h, closes_4h, inputs):
                self._close_position()
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            self._close_position()
            return

        thesis = build_thesis(closes_15m, closes_1h, closes_4h, inputs)
        if thesis is None:
            return

        self._enter(OrderSide.BUY, bar.close.as_double())

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        if self._is_15m_bar(bar):
            self._closes_15m.append(close)
        elif self._is_1h_bar(bar):
            self._closes_1h.append(close)
        elif self._is_4h_bar(bar):
            self._closes_4h.append(close)

    def _maybe_exit_on_stack(self, bar: Bar) -> None:
        if len(self._closes_4h) < self.config.ema_slow:
            return
        if self._should_hard_exit(bar):
            self._close_position()
            return
        if not stack_intact(
            list(self._closes_15m),
            list(self._closes_1h),
            list(self._closes_4h),
            self._scoring_inputs(),
        ):
            self._close_position()

    def _should_hard_exit(self, bar: Bar) -> bool:
        if self._entry_ns is None:
            return False
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return False
        elapsed = bar.ts_event - self._entry_ns
        limit = self.config.hard_timeout_hours * 60 * 60 * 1_000_000_000
        return elapsed >= limit

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_ns = None

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)
        self._entry_ns = self.clock.timestamp_ns()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _position_quantity(self, price: float):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (
            self.composite_15m_type,
            self.composite_1h_type,
            self.composite_4h_type,
            self.bar_15m_type,
            self.bar_1h_type,
            self.bar_4h_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._closes_15m.clear()
        self._closes_1h.clear()
        self._closes_4h.clear()
        self._entry_ns = None
        self._exit_pending = False
        self._pending_reversal = 0

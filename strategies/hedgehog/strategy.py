from __future__ import annotations

from collections import deque
from datetime import timedelta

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

from strategies.hedgehog.scoring import build_thesis
from strategies.hedgehog.scoring import trend_structure


STRATEGY_SLUG = "hedgehog"


class HedgehogConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Multi-timeframe trend basket adapted from Senpi's Hedgehog strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 5.0
    strong_structure: PositiveFloat = 0.8
    allow_short: bool = True
    hard_timeout_hours: PositiveInt = 48
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class Hedgehog(Strategy):
    """4h trend + 1h confirm follower ported from Senpi's Hedgehog basket strategy.

    Evaluates higher-low / lower-high structure on 4-hour, 1-hour, and daily bars.
    Smart Money gates are replaced with daily trend alignment. Positions exit when
    the 4-hour structure flips, goes neutral, or after a hard timeout.

    Managed runtime contract: one netting position, no adds, no reversal (a mismatched
    thesis only closes). Openings go only through the shared capital-fraction decision
    with the Runtime exposure snapshot; the source ``notional_fraction`` maps to
    ``order_fraction`` at venue leverage 1. The added ``stop_loss_pct`` loss exit (not
    in the source) closes when a completed 1-hour signal bar breaches the percentage
    from the actual average entry price. Every exit (stop, trend flip, thesis mismatch,
    hard timeout) latches: cancel open orders and keep closing reduce-only until
    actually flat with no working orders. A position without a strategy position record
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: HedgehogConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 2
        self._signal_lows: deque[float] = deque(maxlen=history)
        self._signal_highs: deque[float] = deque(maxlen=history)
        self._trend_lows: deque[float] = deque(maxlen=history)
        self._trend_highs: deque[float] = deque(maxlen=history)
        self._daily_lows: deque[float] = deque(maxlen=history)
        self._daily_highs: deque[float] = deque(maxlen=history)
        self._entry_ns: int | None = None
        self._exit_pending = False

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated_types: list[BarType] = []

        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            aggregated_types.append(self.composite_bar_type)
            self.subscribe_bars(self.composite_bar_type)

        if self.trend_composite_bar_type is None:
            self.request_bars(self.trend_bar_type, start=start)
            self.subscribe_bars(self.trend_bar_type)
        elif self.trend_composite_bar_type not in aggregated_types:
            aggregated_types.append(self.trend_composite_bar_type)
            self.subscribe_bars(self.trend_composite_bar_type)

        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        elif self.daily_composite_bar_type not in aggregated_types:
            aggregated_types.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)

        if aggregated_types:
            self.request_aggregated_bars(aggregated_types, start=start)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def _is_trend_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite_bar_type is not None and bar.bar_type == self.trend_composite_bar_type

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar) or self._is_daily_bar(bar):
            self._append_bar(bar)
            if self._is_trend_bar(bar):
                self._maybe_exit_on_trend(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if len(self._trend_lows) < self.config.trend_lookback:
            return
        if self._has_pending():
            return

        if self._should_hard_exit(bar):
            self._close_position()
            return

        thesis = build_thesis(
            list(self._signal_lows),
            list(self._signal_highs),
            list(self._trend_lows),
            list(self._trend_highs),
            list(self._daily_lows),
            list(self._daily_highs),
            {
                "trend_lookback": self.config.trend_lookback,
                "min_score": self.config.min_score,
                "strong_structure": self.config.strong_structure,
            },
        )

        if self.portfolio.is_net_long(self.config.instrument_id):
            if thesis is None or thesis["direction"] != "LONG":
                self._close_position()
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if thesis is None or thesis["direction"] != "SHORT":
                self._close_position()
            return

        if thesis is None:
            return

        close = bar.close.as_double()
        if thesis["direction"] == "LONG":
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and thesis["direction"] == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _append_bar(self, bar: Bar) -> None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._signal_lows.append(low)
            self._signal_highs.append(high)
        elif self._is_trend_bar(bar):
            self._trend_lows.append(low)
            self._trend_highs.append(high)
        elif self._is_daily_bar(bar):
            self._daily_lows.append(low)
            self._daily_highs.append(high)

    def _maybe_exit_on_trend(self, bar: Bar) -> None:
        if self._exit_pending:
            return
        if len(self._trend_lows) < self.config.trend_lookback:
            return
        trend_4h, _ = trend_structure(
            list(self._trend_lows),
            list(self._trend_highs),
            self.config.trend_lookback,
        )
        if self.portfolio.is_net_long(self.config.instrument_id):
            if trend_4h != "BULLISH":
                self._close_position()
        elif self.portfolio.is_net_short(self.config.instrument_id):
            if trend_4h != "BEARISH":
                self._close_position()

    def _should_hard_exit(self, bar: Bar) -> bool:
        if self._entry_ns is None:
            return False
        if not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        ):
            return False
        elapsed = bar.ts_event - self._entry_ns
        limit = self.config.hard_timeout_hours * 60 * 60 * 1_000_000_000
        return elapsed >= limit

    def _close_position(self) -> None:
        self._entry_ns = None
        self._latch_exit(True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_ns = self.clock.timestamp_ns()

    def _position_quantity(self, price: float, strategy_size_multiplier: float = 1.0):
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
        for bar_type in (
            self.composite_bar_type,
            self.trend_composite_bar_type,
            self.daily_composite_bar_type,
            self.signal_bar_type,
            self.trend_bar_type,
            self.daily_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signal_lows.clear()
        self._signal_highs.clear()
        self._trend_lows.clear()
        self._trend_highs.clear()
        self._daily_lows.clear()
        self._daily_highs.clear()
        self._entry_ns = None

from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.hyena.scoring import build_thesis


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Hyena short-side DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 60.0:
        return 80.0
    if peak_roe_pct >= 40.0:
        return 65.0
    if peak_roe_pct >= 25.0:
        return 50.0
    if peak_roe_pct >= 15.0:
        return 30.0
    if peak_roe_pct >= 8.0:
        return 0.0
    return None


STRATEGY_SLUG = "hyena"


class HyenaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Risk-off crypto SHORT hedge sleeve ported from Senpi Hyena (Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 5.0
    sm_short_tilt_min_pct: PositiveFloat = 55.0
    sm_strong_tilt_pct: PositiveFloat = 70.0
    crowded_move_pct: PositiveFloat = 2.0
    crowded_long_funding_threshold: PositiveFloat = 0.02
    roe_leverage: PositiveFloat = 4.0
    stop_loss_roe_pct: PositiveFloat = 12.0
    retrace_threshold_roe_pct: PositiveFloat = 8.0
    max_hold_hours: PositiveInt = 30
    weak_peak_cut_minutes: PositiveInt = 90
    weak_peak_min_roe_pct: PositiveFloat = 2.0
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_minutes: PositiveInt = 60
    max_entries_per_day: PositiveInt = 3
    allow_short: bool = True
    allow_long: bool = True
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class Hyena(Strategy):
    """Single-asset ETH risk-off hedge sleeve ported from Senpi Hyena.

    Shorts when crowding proxy, rotation tilt, and 4-hour downtrend align
    (replacing Senpi funding regime and smart-money leaderboard). Optionally
    fades crowded shorts with long entries (contrarian bidirectional). Exits
    use Hyena's tight short-side DSL-style trailing ladder.

    Managed runtime contract: one netting position, no adds, no reversal (an
    opposite thesis only closes). Openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The source
    ``margin_pct x leverage`` sizing (15% x 4) maps to ``order_fraction`` 0.60 at
    venue leverage 1; the source leverage survives only as ``roe_leverage``, which
    scales price moves into the ROE used by every exit threshold. ROE is measured
    from the actual average fill. Every exit latches: cancel open orders and keep
    closing reduce-only until actually flat with no working orders. An open
    position with no known entry state (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, roe_leverage split,
    actual-fill ROE and exit latch.
    """

    def __init__(self, config: HyenaConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * config.roe_leverage:
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x roe_leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 30
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._lows_4h: deque[float] = deque(maxlen=history)
        self._highs_4h: deque[float] = deque(maxlen=history)
        self._lows_1d: deque[float] = deque(maxlen=history)
        self._highs_1d: deque[float] = deque(maxlen=history)
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
        self._last_signal_ns: int | None = None
        self._last_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None
        self._exit_pending = False

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def _scoring_inputs(self) -> dict:
        return {
            "trend_lookback": self.config.trend_lookback,
            "min_score": self.config.min_score,
            "sm_short_tilt_min_pct": self.config.sm_short_tilt_min_pct,
            "sm_strong_tilt_pct": self.config.sm_strong_tilt_pct,
            "crowded_move_pct": self.config.crowded_move_pct,
            "crowded_long_funding_threshold": self.config.crowded_long_funding_threshold,
            "leverage": self.config.roe_leverage,
            "leverage_min": 1,
            "leverage_max": max(1, round(self.config.roe_leverage)),
            "allow_short": self.config.allow_short,
            "allow_long": self.config.allow_long,
        }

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

        for bar_type, composite in (
            (self.trend_bar_type, self.trend_composite_bar_type),
            (self.daily_bar_type, self.daily_composite_bar_type),
        ):
            if composite is None:
                self.request_bars(bar_type, start=start)
                self.subscribe_bars(bar_type)
            elif composite not in aggregated_types:
                aggregated_types.append(composite)
                self.subscribe_bars(composite)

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
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        if len(self._closes_4h) < self.config.trend_lookback or len(self._highs_1d) < self.config.trend_lookback:
            return

        thesis = build_thesis(
            list(self._closes_4h),
            list(self._highs_4h),
            list(self._lows_4h),
            list(self._lows_1d),
            list(self._highs_1d),
            self._scoring_inputs(),
        )

        if self._exit_pending and self._continue_exit():
            return

        if not self.portfolio.is_flat(self.config.instrument_id):
            self._manage_open_position(bar, thesis)
            return

        if self._has_pending():
            return
        if thesis is None:
            return
        if self._recently_signaled(bar.ts_event):
            return
        if not self._can_enter(bar):
            return

        direction = thesis["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return
        if direction == "LONG" and not self.config.allow_long:
            return

        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._enter(side, bar.close.as_double(), float(self.config.roe_leverage), bar.ts_event)

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_1h.append(close)
        elif self._is_trend_bar(bar):
            self._closes_4h.append(close)
            self._lows_4h.append(low)
            self._highs_4h.append(high)
        elif self._is_daily_bar(bar):
            self._lows_1d.append(low)
            self._highs_1d.append(high)

    def _recently_signaled(self, ts_event: int) -> bool:
        if self._last_signal_ns is None:
            return False
        ttl_ns = int(self.config.recent_signal_ttl_seconds) * 1_000_000_000
        return (ts_event - self._last_signal_ns) < ttl_ns

    def _can_enter(self, bar: Bar) -> bool:
        day = self.clock.utc_now().strftime("%Y-%m-%d")
        if self._entry_day != day:
            self._entry_day = day
            self._entries_today = 0
        if self._entries_today >= self.config.max_entries_per_day:
            return False
        if self._last_entry_ns is None:
            return True
        cooldown_ns = int(timedelta(minutes=self.config.cooldown_minutes).total_seconds() * 1_000_000_000)
        return (bar.ts_event - self._last_entry_ns) >= cooldown_ns

    def _manage_open_position(self, bar: Bar, thesis: dict | None) -> bool:
        if self._entry_price is None or self._entry_side is None:
            if self.portfolio.is_flat(self.config.instrument_id):
                self._clear_entry_state()
                return False
            # Open position without known entry state: exit rather than hold unprotected.
            self._close_position("unknown_entry_state")
            return True

        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_minutes = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 60_000_000_000

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        if held_minutes >= float(self.config.max_hold_hours) * 60.0:
            self._close_position("hard_timeout")
            return True

        if held_minutes >= float(self.config.weak_peak_cut_minutes) and self._peak_roe_pct < float(
            self.config.weak_peak_min_roe_pct
        ):
            self._close_position("weak_peak_cut")
            return True

        if self._peak_roe_pct > 0.0 and roe_pct <= self._peak_roe_pct - float(
            self.config.retrace_threshold_roe_pct
        ):
            self._close_position("phase1_retrace")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        if thesis is not None:
            fade = thesis["direction"]
            if self._entry_side == OrderSide.BUY and fade == "SHORT":
                self._close_position("opposite_signal")
                return True
            if self._entry_side == OrderSide.SELL and fade == "LONG":
                self._close_position("opposite_signal")
                return True

        return True

    def _position_roe_pct(self, price: float) -> float:
        entry = self._average_entry_price()
        side = self._entry_side
        leverage = self._entry_leverage
        if entry is None or entry <= 0 or side is None:
            return 0.0
        move_pct = (price - entry) / entry * 100.0
        if side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * leverage

    def _average_entry_price(self) -> float | None:
        """Actual average fill of the open position; the signal close only as fallback."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            return float(positions[0].avg_px_open)
        return self._entry_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Hyena position: {reason}")
        self._exit_pending = True
        self._clear_entry_state()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _continue_exit(self) -> bool:
        """Keep closing until actually flat with nothing pending; True while in progress."""
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0

    def _enter(self, side: OrderSide, price: float, leverage: float, ts_event: int) -> None:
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
        self._entry_price = price
        self._entry_side = side
        self._entry_leverage = leverage
        self._entry_ns = ts_event
        self._peak_roe_pct = 0.0
        self._last_signal_ns = ts_event
        self._last_entry_ns = ts_event
        self._entries_today += 1

    def _position_quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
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
        self._closes_1h.clear()
        self._closes_4h.clear()
        self._lows_4h.clear()
        self._highs_4h.clear()
        self._lows_1d.clear()
        self._highs_1d.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._exit_pending = False

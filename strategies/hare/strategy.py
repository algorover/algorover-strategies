from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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

_DEFAULT_SESSION_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("asia", "00:00", "04:00"),
    ("london", "07:00", "11:00"),
    ("us", "13:30", "17:00"),
)


STRATEGY_SLUG = "hare"


class HareConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Session-gated 15m breakout momentum scalper ported from Senpi Hare."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    trend_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    burst_bars: PositiveInt = 2
    baseline_bars: PositiveInt = 12
    min_burst_pct: PositiveFloat = 0.4
    strong_burst_pct: PositiveFloat = 0.9
    min_volume_ratio: PositiveFloat = 1.3
    min_score: PositiveFloat = 4.0
    margin_pct: PositiveFloat = 12.0
    max_margin_pct: PositiveFloat = 22.0
    std_leverage: PositiveFloat = 6.0
    max_leverage: PositiveFloat = 10.0
    cooldown_minutes: PositiveInt = 45
    stop_loss_roe_pct: PositiveFloat = 8.0
    max_hold_minutes: PositiveInt = 180
    weak_peak_minutes: PositiveInt = 45
    weak_peak_min_roe_pct: PositiveFloat = 1.5
    use_weak_peak_cut: bool = True
    use_session_gate: bool = True
    require_trend_alignment: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.224
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.27


def _parse_hhmm(value: str) -> int | None:
    try:
        hour, minute = str(value).strip().split(":")
        hour_value, minute_value = int(hour), int(minute)
    except (ValueError, AttributeError):
        return None
    if not (0 <= hour_value < 24 and 0 <= minute_value < 60):
        return None
    return hour_value * 60 + minute_value


def _in_session(minute_of_day: int) -> tuple[bool, str | None]:
    for name, start, end in _DEFAULT_SESSION_WINDOWS:
        start_minute = _parse_hhmm(start)
        end_minute = _parse_hhmm(end)
        if start_minute is None or end_minute is None:
            continue
        if start_minute < end_minute:
            inside = start_minute <= minute_of_day < end_minute
        else:
            inside = minute_of_day >= start_minute or minute_of_day < end_minute
        if inside:
            return True, name
    return False, None


def _window_drift_pct(bars: deque[Bar], burst_bars: int) -> float:
    if len(bars) < burst_bars + 1 or burst_bars < 1:
        return 0.0
    recent = list(bars)[-(burst_bars + 1) :]
    start = recent[0].close.as_double()
    end = recent[-1].close.as_double()
    if start <= 0:
        return 0.0
    return (end - start) / start * 100.0


def _volume_expansion(bars: deque[Bar], burst_bars: int, baseline_bars: int) -> float:
    need = burst_bars + baseline_bars
    if len(bars) < need or burst_bars < 1 or baseline_bars < 1:
        return 0.0
    recent = list(bars)[-burst_bars:]
    baseline = list(bars)[-need:-burst_bars]
    base_mean = sum(bar.volume.as_double() for bar in baseline) / len(baseline)
    if base_mean <= 0:
        return 0.0
    recent_mean = sum(bar.volume.as_double() for bar in recent) / len(recent)
    return recent_mean / base_mean


def _trend_structure(bars: deque[Bar]) -> str:
    if len(bars) < 6:
        return "NEUTRAL"
    recent = list(bars)[-6:]
    highs = [bar.high.as_double() for bar in recent]
    lows = [bar.low.as_double() for bar in recent]
    up = sum(1 for index in range(1, len(highs)) if highs[index] > highs[index - 1])
    down = sum(1 for index in range(1, len(lows)) if lows[index] < lows[index - 1])
    threshold = (len(highs) - 1) * 0.6
    if up >= threshold:
        return "UP"
    if down >= threshold:
        return "DOWN"
    return "NEUTRAL"


class Hare(Strategy):
    """Breakout momentum scalper ported from Senpi Hare.

    Scores a 30-minute volume-backed momentum burst on 15-minute bars during
    Asia, London, and US session windows, with a 1-hour trend alignment filter.
    Exits use a simplified scalp risk model: stop loss, weak-peak cut, max hold,
    and opposite-burst flattening.

    Managed runtime contract: one netting position, no adds, no reversal. Openings go
    only through the shared capital-fraction decision with the Runtime exposure
    snapshot. The source score-tiered ``margin_pct x leverage`` sizing is mapped at
    venue leverage 1: ``order_fraction`` is the top-tier notional (score >= 6; preset
    5.6% x 4 = 0.224 of equity) and lower tiers pass a bounded
    ``strategy_size_multiplier`` = tier notional / top-tier notional (<= 1). The tier
    leverage survives only as the ROE multiple used by exit thresholds. ROE is measured
    from the actual average fill. Every exit latches: cancel open orders and keep
    closing reduce-only until actually flat with no working orders. An open position
    with no known entry state (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing with bounded tier
    multiplier, actual-fill ROE and exit latch.
    """

    def __init__(self, config: HareConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.margin_pct > config.max_margin_pct:
            raise ValueError("margin_pct must not exceed max_margin_pct")
        if config.std_leverage > config.max_leverage:
            raise ValueError("std_leverage must not exceed max_leverage")
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * config.std_leverage:
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x std_leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        history_len = config.burst_bars + config.baseline_bars + 2
        self._signal_bars: deque[Bar] = deque(maxlen=history_len)
        self._trend_bars: deque[Bar] = deque(maxlen=6)
        self._last_entry_ns: int | None = None
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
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

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._signal_bars.append(bar)
        if len(self._signal_bars) < self.config.burst_bars + self.config.baseline_bars:
            return

        if self._exit_pending and self._continue_exit():
            return
        if self._has_pending():
            return

        thesis = self._evaluate_thesis()
        if self._manage_open_position(bar, thesis):
            return

        if thesis is None:
            return
        if not self._cooldown_clear(bar):
            return

        side = OrderSide.BUY if thesis["direction"] == "LONG" else OrderSide.SELL
        if side == OrderSide.SELL and not self.config.allow_short:
            return

        margin_pct, leverage = self._sizing(thesis["score"])
        self._enter(side, bar.close.as_double(), self._tier_multiplier(margin_pct, leverage))
        self._last_entry_ns = bar.ts_event
        self._entry_price = bar.close.as_double()
        self._entry_side = side
        self._entry_leverage = leverage

    def _record_bar(self, bar: Bar) -> None:
        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
        elif self._is_signal_bar(bar):
            self._signal_bars.append(bar)

    def _minute_of_day(self, bar: Bar) -> int:
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return timestamp.hour * 60 + timestamp.minute

    def _cooldown_clear(self, bar: Bar) -> bool:
        if self._last_entry_ns is None:
            return True
        elapsed = bar.ts_event - self._last_entry_ns
        cooldown_ns = self.config.cooldown_minutes * 60 * 1_000_000_000
        return elapsed >= cooldown_ns

    def _evaluate_thesis(self) -> dict | None:
        if self.config.use_session_gate:
            in_session, session = _in_session(self._minute_of_day(self._signal_bars[-1]))
            if not in_session:
                return None
        else:
            session = "all"

        drift = _window_drift_pct(self._signal_bars, self.config.burst_bars)
        if abs(drift) < self.config.min_burst_pct:
            return None

        volume_ratio = _volume_expansion(
            self._signal_bars,
            self.config.burst_bars,
            self.config.baseline_bars,
        )
        if volume_ratio < self.config.min_volume_ratio:
            return None

        direction = "LONG" if drift > 0 else "SHORT"
        score = 4.0
        reasons = [f"{session} {self.config.burst_bars * 15}m burst {drift:+.2f}%"]
        if abs(drift) >= self.config.strong_burst_pct:
            score += 1.0
            reasons.append("burst is strong")

        trend = _trend_structure(self._trend_bars)
        aligned = (trend == "UP" and direction == "LONG") or (trend == "DOWN" and direction == "SHORT")
        if aligned:
            score += 1.0
            reasons.append(f"1h trend {trend} agrees")
        elif trend != "NEUTRAL":
            score -= 1.0
            reasons.append(f"1h trend {trend} opposes")
            if self.config.require_trend_alignment:
                return None

        score = max(0.0, score)
        if score < self.config.min_score:
            return None

        return {
            "direction": direction,
            "score": score,
            "drift": drift,
            "vol_ratio": volume_ratio,
            "trend_1h": trend,
            "session": session,
            "reasons": reasons,
        }

    def _sizing(self, score: float) -> tuple[float, float]:
        base_margin = float(self.config.margin_pct)
        cap = float(self.config.max_margin_pct)
        std_leverage = float(self.config.std_leverage)
        max_leverage = float(self.config.max_leverage)
        if score >= 6.0:
            return min(base_margin * 1.4, cap), max_leverage
        if score >= 5.0:
            return min(base_margin * 1.2, cap), min(std_leverage + 2.0, max_leverage)
        return base_margin, std_leverage

    def _tier_multiplier(self, margin_pct: float, leverage: float) -> float:
        """Tier notional over the top-tier (score >= 6) notional; bounded to (0, 1]."""
        top_margin, top_leverage = self._sizing(6.0)
        top = top_margin * top_leverage
        if top <= 0.0:
            return 1.0
        return max(0.0, min(margin_pct * leverage / top, 1.0))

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
        held_minutes = (bar.ts_event - (self._last_entry_ns or bar.ts_event)) / 60_000_000_000

        # Rounded to avoid float boundary misses at exactly the stop level.
        if round(roe_pct, 9) <= -self.config.stop_loss_roe_pct:
            self._close_position("stop_loss")
            return True

        if held_minutes >= self.config.max_hold_minutes:
            self._close_position("max_hold")
            return True

        if (
            self.config.use_weak_peak_cut
            and held_minutes >= self.config.weak_peak_minutes
            and roe_pct < self.config.weak_peak_min_roe_pct
        ):
            self._close_position("weak_peak")
            return True

        return True

    def _position_roe_pct(self, price: float) -> float:
        entry = self._average_entry_price()
        if entry is None or entry <= 0 or self._entry_side is None:
            return 0.0
        move_pct = (price - entry) / entry * 100.0
        if self._entry_side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * self._entry_leverage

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
        self.log.info(f"Closing Hare position: {reason}")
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

    def _enter(self, side: OrderSide, price: float, size_multiplier: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, size_multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.trend_composite_bar_type or self.trend_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signal_bars.clear()
        self._trend_bars.clear()
        self._last_entry_ns = None
        self._clear_entry_state()

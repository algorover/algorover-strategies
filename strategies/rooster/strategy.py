from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _parse_hhmm(value: str) -> int | None:
    try:
        hour, minute = str(value).strip().split(":")
        hour_i, minute_i = int(hour), int(minute)
    except (ValueError, AttributeError):
        return None
    if not (0 <= hour_i < 24 and 0 <= minute_i < 60):
        return None
    return hour_i * 60 + minute_i


def _session_phase(
    minute_of_day: int,
    opens_hhmm: list[str],
    pre_open_minutes: int,
) -> tuple[str, int | None, int | None]:
    if not opens_hhmm:
        return "idle", None, None

    span = max(1, pre_open_minutes)
    best: tuple[int, int] | None = None
    for raw in opens_hhmm:
        open_minute = _parse_hhmm(raw)
        if open_minute is None:
            continue
        delta = (open_minute - minute_of_day) % 1440
        if 0 < delta <= span and (best is None or delta < best[1]):
            best = (open_minute, delta)

    if best is None:
        return "idle", None, None
    return "pre_open", best[0], best[1]


def _window_drift_pct(bars: deque[Bar], window_bars: int) -> float:
    if len(bars) < window_bars + 1 or window_bars < 1:
        return 0.0
    recent = list(bars)[-(window_bars + 1) :]
    start = recent[0].close.as_double()
    end = recent[-1].close.as_double()
    if start <= 0:
        return 0.0
    return (end - start) / start * 100.0


def _volume_expansion(bars: deque[Bar], window_bars: int, baseline_bars: int) -> float:
    need = window_bars + baseline_bars
    if len(bars) < need or window_bars < 1 or baseline_bars < 1:
        return 0.0
    recent = list(bars)[-window_bars:]
    base = list(bars)[-need:-window_bars]
    base_mean = sum(bar.volume.as_double() for bar in base) / len(base)
    if base_mean <= 0:
        return 0.0
    recent_mean = sum(bar.volume.as_double() for bar in recent) / len(recent)
    return recent_mean / base_mean


def _prior_range_position(
    bars: deque[Bar],
    window_bars: int,
    prior_bars: int,
) -> float | None:
    need = window_bars + prior_bars
    if len(bars) < need or prior_bars < 2:
        return None
    prior = list(bars)[-need:-window_bars] if window_bars > 0 else list(bars)[-prior_bars:]
    hi = max(bar.high.as_double() for bar in prior)
    lo = min(bar.low.as_double() for bar in prior)
    if hi <= lo:
        return None
    last = bars[-1].close.as_double()
    return max(0.0, min(1.0, (last - lo) / (hi - lo)))


def _trend_structure(bars: deque[Bar], lookback: int = 6) -> tuple[str, float]:
    if len(bars) < lookback:
        return "NEUTRAL", 0.0
    recent = list(bars)[-lookback:]
    highs = [bar.high.as_double() for bar in recent]
    lows = [bar.low.as_double() for bar in recent]
    up = sum(1 for index in range(1, len(highs)) if highs[index] > highs[index - 1])
    down = sum(1 for index in range(1, len(lows)) if lows[index] < lows[index - 1])
    count = len(highs) - 1
    if up >= count * 0.6:
        return "UP", up / count
    if down >= count * 0.6:
        return "DOWN", down / count
    return "NEUTRAL", 0.0


STRATEGY_SLUG = "rooster"


class RoosterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Pre-session-open drift + volume strategy ported from Senpi Rooster."""

    instrument_id: InstrumentId
    bar_type: BarType
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    session_opens_utc: str = "13:30,08:00"
    pre_open_minutes: PositiveInt = 45
    min_score: PositiveFloat = 5.0
    min_drift_pct: PositiveFloat = 0.35
    strong_drift_pct: PositiveFloat = 0.9
    min_volume_ratio: PositiveFloat = 1.15
    window_bars: PositiveInt = 3
    baseline_bars: PositiveInt = 16
    prior_range_bars: PositiveInt = 24
    breakout_high_pct: PositiveFloat = 0.8
    breakout_low_pct: PositiveFloat = 0.2
    trend_lookback: PositiveInt = 6
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 15.0
    hard_timeout_hours: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.432


class Rooster(Strategy):
    """Session-open drift strategy: positions into UTC session opens on 15m bars.

    During the pre-open window the strategy scores drift, volume expansion,
    prior-range breakout, and 4-hour trend context. Entries fire at most once
    per session open. Exits use a fixed stop, a post-open hard timeout, or a
    reverse signal.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; stop, timeout
    and reverse exits latch reduce-only closes until flat; the stop is read from this
    strategy's open position (actual average entry), and a net position without one is closed.
    """

    def __init__(self, config: RoosterConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        history = config.window_bars + config.baseline_bars + config.prior_range_bars + 5
        self._signal_bars: deque[Bar] = deque(maxlen=history)
        self._trend_bars: deque[Bar] = deque(maxlen=config.trend_lookback)
        self._session_opens = [
            token.strip()
            for token in config.session_opens_utc.split(",")
            if token.strip()
        ]
        self._fired_sessions: set[str] = set()
        self._entry_session_open: datetime | None = None
        self._entry_side: OrderSide | None = None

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
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

        if self.trend_composite_bar_type is None:
            self.request_bars(self.trend_bar_type, start=start)
            self.subscribe_bars(self.trend_bar_type)
        else:
            self.request_aggregated_bars([self.trend_composite_bar_type], start=start)
            self.subscribe_bars(self.trend_composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        return bar.bar_type == self.config.bar_type

    def _is_trend_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite_bar_type is not None and bar.bar_type == self.trend_composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._update_history(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._update_history(bar)
        if self._exit_pending and self._latch_exit(
            not self.portfolio.is_flat(self.config.instrument_id),
        ):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if self._manage_open_position(bar):
            return

        if len(self._signal_bars) < self.config.window_bars + self.config.baseline_bars:
            return

        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        minute_of_day = bar_time.hour * 60 + bar_time.minute
        phase, open_minute, _minutes_to_open = _session_phase(
            minute_of_day,
            self._session_opens,
            self.config.pre_open_minutes,
        )
        if phase != "pre_open" or open_minute is None:
            return

        session_key = f"{bar_time.date().isoformat()}:{open_minute}"
        if session_key in self._fired_sessions:
            return

        thesis = self._build_thesis(_minutes_to_open or 0, open_minute)
        if thesis is None or thesis["score"] < self.config.min_score:
            return

        direction = thesis["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return

        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        if self._enter(side, bar.close.as_double()):
            self._fired_sessions.add(session_key)
            open_hour, open_min = divmod(open_minute, 60)
            self._entry_session_open = bar_time.replace(
                hour=open_hour,
                minute=open_min,
                second=0,
                microsecond=0,
            )
            if self._entry_session_open < bar_time:
                self._entry_session_open += timedelta(days=1)
            self._entry_side = side

    def _update_history(self, bar: Bar) -> None:
        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return
        if self._is_signal_bar(bar):
            self._signal_bars.append(bar)

    def _build_thesis(self, minutes_to_open: int, open_minute: int) -> dict | None:
        drift = _window_drift_pct(self._signal_bars, self.config.window_bars)
        if abs(drift) < self.config.min_drift_pct:
            return None

        direction = "LONG" if drift > 0 else "SHORT"
        score = 3.0
        reasons = [f"pre-open drift {drift:+.2f}% over {self.config.window_bars * 15}m"]

        vol_ratio = _volume_expansion(
            self._signal_bars,
            self.config.window_bars,
            self.config.baseline_bars,
        )
        if vol_ratio >= self.config.min_volume_ratio:
            score += 2.0
            reasons.append(f"volume {vol_ratio:.2f}x baseline")
        else:
            reasons.append(f"volume only {vol_ratio:.2f}x baseline (thin)")

        range_pos = _prior_range_position(
            self._signal_bars,
            self.config.window_bars,
            self.config.prior_range_bars,
        )
        if range_pos is not None:
            if direction == "LONG" and range_pos >= self.config.breakout_high_pct:
                score += 2.0
                reasons.append(f"breaking prior range high (pos {range_pos:.2f})")
            elif direction == "SHORT" and range_pos <= self.config.breakout_low_pct:
                score += 2.0
                reasons.append(f"breaking prior range low (pos {range_pos:.2f})")
            else:
                reasons.append(f"mid prior range (pos {range_pos:.2f})")

        trend_4h, _ = _trend_structure(self._trend_bars, self.config.trend_lookback)
        if (trend_4h == "UP" and direction == "LONG") or (trend_4h == "DOWN" and direction == "SHORT"):
            score += 1.0
            reasons.append(f"4h trend {trend_4h} agrees")
        elif trend_4h != "NEUTRAL":
            score -= 1.0
            reasons.append(f"4h trend {trend_4h} opposes")

        if abs(drift) >= self.config.strong_drift_pct:
            reasons.append("drift is strong")

        open_hour, open_min = divmod(open_minute, 60)
        return {
            "direction": direction,
            "score": max(0.0, score),
            "drift_pct": drift,
            "vol_ratio": vol_ratio,
            "range_pos": range_pos,
            "trend_4h": trend_4h,
            "minutes_to_open": minutes_to_open,
            "session_open_utc": f"{open_hour:02d}:{open_min:02d}",
            "reasons": reasons,
        }

    def _manage_open_position(self, bar: Bar) -> bool:
        if not self.portfolio.is_flat(self.config.instrument_id):
            bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
            price = bar.close.as_double()

            if self._entry_session_open is not None:
                deadline = self._entry_session_open + timedelta(hours=self.config.hard_timeout_hours)
                if bar_time >= deadline:
                    self._clear_entry_state()
                    self._latch_exit(True)
                    return True

            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._clear_entry_state()
                self._latch_exit(True)
                return True
            pct = float(self.config.stop_loss_pct)
            for position in positions:
                entry = float(position.avg_px_open)
                if entry <= 0:
                    continue
                # Fixed stop from the actual average entry on the completed-bar close (source basis).
                if position.is_long:
                    hit = price * 100.0 <= entry * (100.0 - pct)
                else:
                    hit = price * 100.0 >= entry * (100.0 + pct)
                if hit:
                    self._clear_entry_state()
                    self._latch_exit(True)
                    return True

            minute_of_day = bar_time.hour * 60 + bar_time.minute
            phase, open_minute, _ = _session_phase(
                minute_of_day,
                self._session_opens,
                self.config.pre_open_minutes,
            )
            if phase == "pre_open" and open_minute is not None:
                thesis = self._build_thesis(0, open_minute)
                if thesis is not None and self._entry_side is not None:
                    reverse = (self._entry_side == OrderSide.BUY and thesis["direction"] == "SHORT") or (
                        self._entry_side == OrderSide.SELL and thesis["direction"] == "LONG"
                    )
                    if reverse and thesis["score"] >= self.config.min_score:
                        self._clear_entry_state()
                        self._latch_exit(True)
                        return True
            return True

        self._clear_entry_state()
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_entry_state(self) -> None:
        self._entry_session_open = None
        self._entry_side = None

    def _enter(self, side: OrderSide, price: float) -> bool:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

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
        self.unsubscribe_bars(self.config.bar_type)
        self.unsubscribe_bars(self.trend_composite_bar_type or self.trend_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signal_bars.clear()
        self._trend_bars.clear()
        self._fired_sessions.clear()
        self._clear_entry_state()

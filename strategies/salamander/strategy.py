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


STRATEGY_SLUG = "salamander"


def _trend_4h(bars: deque[Bar], lookback: int = 6) -> str:
    if len(bars) < lookback:
        return "NEUTRAL"
    recent = list(bars)[-lookback:]
    lows = [bar.low.as_double() for bar in recent]
    highs = [bar.high.as_double() for bar in recent]
    higher_lows = sum(1 for index in range(1, len(lows)) if lows[index] > lows[index - 1])
    lower_highs = sum(1 for index in range(1, len(highs)) if highs[index] < highs[index - 1])
    total = lookback - 1
    if higher_lows >= total * 0.6:
        return "BULLISH"
    if lower_highs >= total * 0.6:
        return "BEARISH"
    return "NEUTRAL"


def _detect_pullback(
    bars: deque[Bar],
    lookback_hours: int,
    min_pct: float,
    max_pct: float,
    trend: str,
) -> tuple[str | None, float]:
    if len(bars) < lookback_hours + 1 or trend == "NEUTRAL":
        return None, 0.0

    window = list(bars)[-lookback_hours:]
    closes = [bar.close.as_double() for bar in window]
    if not closes or closes[-1] <= 0:
        return None, 0.0

    if trend == "BULLISH":
        recent_high = max(closes[:-1])
        if recent_high <= 0:
            return None, 0.0
        pullback_pct = ((recent_high - closes[-1]) / recent_high) * 100.0
        if min_pct <= pullback_pct <= max_pct:
            return "LONG", pullback_pct
    else:
        recent_low = min(closes[:-1])
        if recent_low <= 0:
            return None, 0.0
        rally_pct = ((closes[-1] - recent_low) / recent_low) * 100.0
        if min_pct <= rally_pct <= max_pct:
            return "SHORT", rally_pct
    return None, 0.0


def _daily_trend(bars: deque[Bar], lookback: int = 5) -> str:
    if len(bars) < lookback:
        return "NEUTRAL"
    recent = list(bars)[-lookback:]
    closes = [bar.close.as_double() for bar in recent]
    if closes[0] <= 0:
        return "NEUTRAL"
    move_pct = (closes[-1] - closes[0]) / closes[0] * 100.0
    if move_pct >= 2.0:
        return "BULLISH"
    if move_pct <= -2.0:
        return "BEARISH"
    return "NEUTRAL"


class SalamanderConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Pullback catcher within an established 4h trend, ported from Senpi Salamander."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    pullback_lookback_hours: PositiveInt = 24
    pullback_min_pct: PositiveFloat = 3.0
    pullback_max_pct: PositiveFloat = 7.0
    min_score: PositiveFloat = 5.0
    roe_leverage: PositiveFloat = 3.0
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_hours: PositiveInt = 4
    require_daily_trend: bool = True
    allow_short: bool = True
    phase1_max_loss_pct: PositiveFloat = 10.0
    phase2_trigger_pct: PositiveFloat = 10.0
    phase2_lock_pct: PositiveFloat = 1.0
    phase2_tight_trigger_pct: PositiveFloat = 20.0
    phase2_tight_lock_pct: PositiveFloat = 25.0
    hard_timeout_hours: PositiveInt = 48
    weak_peak_minutes: PositiveInt = 90
    weak_peak_min_roe_pct: PositiveFloat = 3.0
    use_weak_peak_cut: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Salamander(Strategy):
    """Pullback catcher ported from Senpi's Salamander strategy.

    Enters long on a 3-7% 1-hour dip inside a bullish 4-hour trend, or short on
    a 3-7% rally inside a bearish 4-hour trend. Smart-money gating is replaced by
    a daily trend alignment filter. Exits use a simplified asymmetric trailing
    model inspired by Senpi's wide pullback DSL preset.

    Managed runtime contract: one netting position, no adds, no reversal. Openings go
    only through the shared capital-fraction decision with the Runtime exposure snapshot.
    The source ``balance x margin_pct x min(leverage, max_leverage)`` sizing (10% x 3 =
    notional 0.3 of equity in the default preset) maps to ``order_fraction`` at venue
    leverage 1. The source leverage survives only as ``roe_leverage``, which scales price
    moves into the ROE used by every exit threshold; ROE is measured from the actual
    average fill. Every exit latches: cancel open orders and keep closing reduce-only
    until actually flat with no working orders. An open position with no known entry
    state (for example after a restart) is closed instead of being held or added to.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, roe_leverage split,
    actual-fill ROE, restart protection and exit latch.
    """

    def __init__(self, config: SalamanderConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.roe_leverage < 1.0:
            raise ValueError("roe_leverage must be >= 1")
        if not 0.1 <= config.phase1_max_loss_pct < 100.0 * config.roe_leverage:
            raise ValueError("phase1_max_loss_pct must be at least 0.1 and below 100 x roe_leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        signal_len = config.pullback_lookback_hours + 2
        self._signal_bars: deque[Bar] = deque(maxlen=signal_len)
        self._trend_bars: deque[Bar] = deque(maxlen=config.trend_lookback)
        self._daily_bars: deque[Bar] = deque(maxlen=6)
        self._signaled_ts: float | None = None
        self._last_entry_ns: int | None = None
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._peak_roe_pct: float = 0.0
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
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return

        if self._is_daily_bar(bar):
            self._daily_bars.append(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._signal_bars.append(bar)
        if len(self._signal_bars) < self.config.pullback_lookback_hours + 1:
            return
        if self._exit_pending and self._continue_exit():
            return
        if self._has_pending():
            return

        thesis = self._evaluate_thesis()
        if self._manage_open_position(bar):
            return

        if thesis is None:
            return
        if not self._cooldown_clear(bar):
            return
        if self._was_recently_signaled(bar):
            return
        if not self.portfolio.is_flat(self.config.instrument_id):
            return

        side = OrderSide.BUY if thesis["direction"] == "LONG" else OrderSide.SELL
        if side == OrderSide.SELL and not self.config.allow_short:
            return

        submitted = self._enter(side, bar.close.as_double())
        # Source behaviour: signal TTL and cooldown advance on every qualified signal.
        now_ts = bar.ts_event / 1_000_000_000.0
        self._signaled_ts = now_ts
        self._last_entry_ns = bar.ts_event
        if submitted:
            self._entry_price = bar.close.as_double()
            self._entry_side = side
            self._entry_leverage = float(self.config.roe_leverage)
            self._peak_roe_pct = 0.0

    def _record_bar(self, bar: Bar) -> None:
        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
        elif self._is_daily_bar(bar):
            self._daily_bars.append(bar)
        elif self._is_signal_bar(bar):
            self._signal_bars.append(bar)

    def _evaluate_thesis(self) -> dict | None:
        trend = _trend_4h(self._trend_bars, self.config.trend_lookback)
        if trend == "NEUTRAL":
            return None

        direction, pullback_pct = _detect_pullback(
            self._signal_bars,
            self.config.pullback_lookback_hours,
            float(self.config.pullback_min_pct),
            float(self.config.pullback_max_pct),
            trend,
        )
        if direction is None:
            return None

        daily = _daily_trend(self._daily_bars)
        if self.config.require_daily_trend:
            if daily == "NEUTRAL":
                return None
            if (daily == "BULLISH" and direction != "LONG") or (daily == "BEARISH" and direction != "SHORT"):
                return None

        score = 0.0
        reasons: list[str] = []
        score += 3.0
        reasons.append(f"4h_{trend.lower()}_trend")
        score += 2.0
        reasons.append(f"pullback_{pullback_pct:+.2f}%")
        if 4.0 <= pullback_pct <= 6.0:
            score += 1.0
            reasons.append("pullback_in_midpoint")
        score += 2.0
        reasons.append(f"daily_{daily.lower()}_aligned")
        if trend == "BULLISH" and pullback_pct >= 4.5:
            score += 1.0
            reasons.append("deep_pullback_in_trend")

        if score < float(self.config.min_score):
            return None

        return {
            "direction": direction,
            "score": score,
            "pullback_pct": pullback_pct,
            "trend_4h": trend,
            "trend_daily": daily,
            "reasons": reasons,
        }

    def _cooldown_clear(self, bar: Bar) -> bool:
        if self._last_entry_ns is None:
            return True
        elapsed = bar.ts_event - self._last_entry_ns
        cooldown_ns = self.config.cooldown_hours * 3600 * 1_000_000_000
        return elapsed >= cooldown_ns

    def _was_recently_signaled(self, bar: Bar) -> bool:
        if self._signaled_ts is None:
            return False
        now_ts = bar.ts_event / 1_000_000_000.0
        return (now_ts - self._signaled_ts) < float(self.config.recent_signal_ttl_seconds)

    def _manage_open_position(self, bar: Bar) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        if self._entry_price is None or self._entry_side is None:
            # Open position without known entry state (e.g. restart): exit, never add.
            self._close_position("unknown_entry_state")
            return True

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_minutes = (bar.ts_event - (self._last_entry_ns or bar.ts_event)) / 60_000_000_000

        # Rounded to avoid float boundary misses at exactly the stop level.
        if round(roe_pct, 9) <= -float(self.config.phase1_max_loss_pct):
            self._close_position("phase1_stop")
            return True

        if held_minutes >= float(self.config.hard_timeout_hours) * 60.0:
            self._close_position("hard_timeout")
            return True

        if (
            self.config.use_weak_peak_cut
            and held_minutes >= float(self.config.weak_peak_minutes)
            and roe_pct < float(self.config.weak_peak_min_roe_pct)
        ):
            self._close_position("weak_peak")
            return True

        lock_pct = self._active_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("phase2_trail")
                return True

        return True

    def _active_lock_pct(self, peak_roe_pct: float) -> float | None:
        if peak_roe_pct >= float(self.config.phase2_tight_trigger_pct):
            return float(self.config.phase2_tight_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_trigger_pct):
            return float(self.config.phase2_lock_pct)
        return None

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

    def _position_roe_pct(self, price: float) -> float:
        entry = self._average_entry_price()
        if entry is None or entry <= 0 or self._entry_side is None:
            return 0.0
        move_pct = (price - entry) / entry * 100.0
        if self._entry_side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * self._entry_leverage

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Salamander position: {reason}")
        self._exit_pending = True
        self._clear_entry_state()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._peak_roe_pct = 0.0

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
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.trend_composite_bar_type or self.trend_bar_type)
        self.unsubscribe_bars(self.daily_composite_bar_type or self.daily_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signal_bars.clear()
        self._trend_bars.clear()
        self._daily_bars.clear()
        self._signaled_ts = None
        self._last_entry_ns = None
        self._clear_entry_state()

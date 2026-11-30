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


STRATEGY_SLUG = "hawk"


class HawkConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """7-day range breakout strategy ported from Senpi Hawk."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    breakout_lookback_hours: PositiveInt = 168
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 4.0
    volume_spike_ratio: PositiveFloat = 1.5
    roe_leverage: PositiveFloat = 5.0
    stop_loss_roe_pct: PositiveFloat = 8.0
    max_hold_hours: PositiveInt = 24
    weak_peak_hours: PositiveInt = 1
    weak_peak_min_roe_pct: PositiveFloat = 3.0
    recent_signal_ttl_hours: PositiveInt = 4
    cooldown_hours: PositiveInt = 4
    max_entries_per_day: PositiveInt = 2
    use_4h_trend_gate: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def _detect_breakout(closes: list[float], lookback: int) -> tuple[str | None, float]:
    if len(closes) < lookback + 1:
        return None, 0.0
    window = closes[-lookback:]
    latest_close = closes[-1]
    prior_closes = window[:-1]
    if not prior_closes or latest_close <= 0:
        return None, 0.0
    high = max(prior_closes)
    low = min(prior_closes)
    if latest_close > high:
        return "LONG", ((latest_close - high) / high) * 100.0
    if latest_close < low:
        return "SHORT", ((low - latest_close) / low) * 100.0
    return None, 0.0


def _trend_4h(bars: deque[Bar], lookback: int) -> str:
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


def _volume_ratio(volumes: list[float]) -> float:
    if len(volumes) < 10:
        return 1.0
    avg_prior = sum(volumes[-10:-1]) / 9.0
    latest_vol = volumes[-1]
    if avg_prior <= 0:
        return 1.0
    return latest_vol / avg_prior


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    if peak_roe_pct >= 100.0:
        return 85.0
    if peak_roe_pct >= 75.0:
        return 75.0
    if peak_roe_pct >= 50.0:
        return 60.0
    if peak_roe_pct >= 30.0:
        return 40.0
    if peak_roe_pct >= 20.0:
        return 25.0
    if peak_roe_pct >= 10.0:
        return 0.0
    return None


def _build_thesis(
    closes: list[float],
    volumes: list[float],
    trend: str,
    *,
    lookback: int,
    min_score: float,
    volume_spike_ratio: float,
    use_4h_trend_gate: bool,
) -> dict | None:
    direction, magnitude_pct = _detect_breakout(closes, lookback)
    if direction is None:
        return None

    if use_4h_trend_gate:
        aligned = (direction == "LONG" and trend == "BULLISH") or (
            direction == "SHORT" and trend == "BEARISH"
        )
        if not aligned:
            return None

    vol_x = _volume_ratio(volumes)
    score = 0.0
    reasons: list[str] = []

    if magnitude_pct >= 1.0:
        score += 3.0
        reasons.append(f"breakout_strong_{magnitude_pct:+.2f}%")
    elif magnitude_pct >= 0.3:
        score += 2.0
        reasons.append(f"breakout_{magnitude_pct:+.2f}%")
    else:
        score += 1.0
        reasons.append(f"breakout_weak_{magnitude_pct:+.2f}%")

    if use_4h_trend_gate:
        score += 2.0
        reasons.append(f"4h_trend_aligned_{trend.lower()}")

    if vol_x >= volume_spike_ratio:
        score += 1.0
        reasons.append(f"vol_{vol_x:.1f}x")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "breakout_pct": round(magnitude_pct, 3),
        "trend_4h": trend,
        "volume_ratio": round(vol_x, 2),
    }


class Hawk(Strategy):
    """7-day range breakout strategy ported from Senpi Hawk.

    Enters long when price breaks above the prior 7-day high or short on a break
    below the 7-day low, with a 4-hour trend gate replacing Senpi's smart-money
    filter. Exits use a simplified asymmetric profile: tight stop on failed
    breakouts and a wide trailing ladder for winners.

    Managed runtime contract: one netting position, no adds, no reversal (an opposite
    breakout only closes). Openings go only through the shared capital-fraction decision
    with the Runtime exposure snapshot. The source ``margin_pct x leverage`` sizing
    (20% x 5 = notional 1.0 of equity) maps to ``order_fraction`` 1.0 at venue leverage
    1; the source leverage survives only as ``roe_leverage``, which scales price moves
    into the ROE used by every exit threshold. ROE is measured from the actual average
    fill. Every exit latches: cancel open orders and keep closing reduce-only until
    actually flat with no working orders. An open position with no known entry state
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, roe_leverage split,
    actual-fill ROE and exit latch.
    """

    def __init__(self, config: HawkConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * config.roe_leverage:
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x roe_leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        history_len = config.breakout_lookback_hours + 12
        self._closes: deque[float] = deque(maxlen=history_len)
        self._volumes: deque[float] = deque(maxlen=history_len)
        self._trend_bars: deque[Bar] = deque(maxlen=config.trend_lookback)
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
        if not isinstance(data, Bar):
            return
        if self._is_trend_bar(data):
            self._trend_bars.append(data)
            return
        if self._is_signal_bar(data):
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        min_bars = self.config.breakout_lookback_hours + 1
        if len(self._closes) < min_bars:
            return

        thesis = _build_thesis(
            list(self._closes),
            list(self._volumes),
            _trend_4h(self._trend_bars, self.config.trend_lookback),
            lookback=self.config.breakout_lookback_hours,
            min_score=float(self.config.min_score),
            volume_spike_ratio=float(self.config.volume_spike_ratio),
            use_4h_trend_gate=self.config.use_4h_trend_gate,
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

        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._enter(side, bar.close.as_double(), float(self.config.roe_leverage), bar.ts_event)

    def _append_bar(self, bar: Bar) -> None:
        self._closes.append(bar.close.as_double())
        self._volumes.append(bar.volume.as_double())

    def _recently_signaled(self, ts_event: int) -> bool:
        if self._last_signal_ns is None:
            return False
        ttl_ns = int(self.config.recent_signal_ttl_hours) * 3_600 * 1_000_000_000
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
        cooldown_ns = int(timedelta(hours=self.config.cooldown_hours).total_seconds() * 1_000_000_000)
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
        held_hours = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 3_600_000_000_000

        # Rounded to avoid float boundary misses at exactly the stop level.
        if round(roe_pct, 9) <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        if (
            held_hours >= float(self.config.weak_peak_hours)
            and self._peak_roe_pct < float(self.config.weak_peak_min_roe_pct)
        ):
            self._close_position("weak_peak")
            return True

        if held_hours >= float(self.config.max_hold_hours):
            self._close_position("hard_timeout")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        if thesis is not None:
            if self._entry_side == OrderSide.BUY and thesis["direction"] == "SHORT":
                self._close_position("opposite_breakout")
                return True
            if self._entry_side == OrderSide.SELL and thesis["direction"] == "LONG":
                self._close_position("opposite_breakout")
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
        self.log.info(f"Closing Hawk position: {reason}")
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
        self._closes.clear()
        self._volumes.clear()
        self._trend_bars.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

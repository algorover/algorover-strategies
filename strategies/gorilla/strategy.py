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

from strategies.gorilla.scoring import band_for
from strategies.gorilla.scoring import build_posture
from strategies.gorilla.scoring import pulse_stance_eth
from strategies.gorilla.scoring import score_candidate
from strategies.gorilla.scoring import sizing_for

STRATEGY_SLUG = "gorilla"
BANDS = ("apex", "good", "base")


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Gorilla wide DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 100.0:
        return 80.0
    if peak_roe_pct >= 55.0:
        return 62.0
    if peak_roe_pct >= 25.0:
        return 40.0
    if peak_roe_pct >= 10.0:
        return 0.0
    return None


class GorillaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Weekly regime allocator ported from Senpi Gorilla (single-asset ETH Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    recalibration_hours: PositiveFloat = 168.0
    min_score: PositiveFloat = 6.0
    good_score: PositiveFloat = 7.0
    apex_score: PositiveFloat = 8.5
    risk_off_size_scale: PositiveFloat = 0.7
    mixed_size_scale: PositiveFloat = 0.6
    leverage_tier_apex: PositiveFloat = 5.0
    leverage_tier_good: PositiveFloat = 4.0
    leverage_tier_base: PositiveFloat = 3.0
    margin_pct_tier_apex: PositiveFloat = 16.0
    margin_pct_tier_good: PositiveFloat = 12.0
    margin_pct_tier_base: PositiveFloat = 8.0
    stop_loss_roe_pct: PositiveFloat = 20.0
    weak_peak_cut_roe_pct: PositiveFloat = 2.5
    weak_peak_cut_hours: PositiveInt = 168
    recent_signal_ttl_seconds: PositiveInt = 86400
    cooldown_hours: PositiveInt = 24
    max_entries_per_day: PositiveInt = 1
    max_tier_leverage: PositiveFloat = 5.0
    allow_short: bool = False
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class Gorilla(Strategy):
    """Single-asset ETH weekly regime allocator ported from Senpi Gorilla.

    Rebuilds a standing risk posture every week from 1-day and 4-hour trend
    structure (replacing Senpi's cross-asset pulse and smart-money cohorts).
    Opens when the posture direction and hourly tape confirm. Exits use
    Gorilla's wide DSL-style trailing ladder with a 20% catastrophic stop and
    a 7-day weak-peak cut — regime flips do not force-close (rotate-by-attrition).

    Managed runtime contract: one netting position, no adds, no reversal. Openings
    go only through the shared capital-fraction decision with the Runtime exposure
    snapshot. The source tier dictionaries are expanded into scalar fields with the
    same values. Source sizing ``margin_pct_tier x size_scale x leverage_tier`` of
    account equity maps to ``order_fraction`` (preset 0.80 = apex 16% x 5 at venue
    leverage 1) times a dimensionless ``strategy_size_multiplier`` equal to the
    band's source notional divided by the apex full-size notional (<= 1). The tier
    leverage (capped by ``max_tier_leverage``) survives only as the ROE leverage used
    by every exit threshold; ROE is measured from the actual average fill. Every exit
    latches: cancel open orders and keep closing reduce-only until actually flat with
    no working orders. An open position with no known entry state (for example after
    a restart, when the tier ROE leverage is unknown) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, scalar tier fields,
    actual-fill ROE and exit latch.
    """

    def __init__(self, config: GorillaConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.risk_off_size_scale > 1.0 or config.mixed_size_scale > 1.0:
            raise ValueError("risk_off_size_scale and mixed_size_scale must be <= 1")
        min_roe_leverage = min(
            max(1.0, min(float(getattr(config, f"leverage_tier_{band}")), float(config.max_tier_leverage)))
            for band in BANDS
        )
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * min_roe_leverage:
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x the lowest tier leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 30
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._lows_1h: deque[float] = deque(maxlen=history)
        self._highs_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._lows_4h: deque[float] = deque(maxlen=history)
        self._highs_4h: deque[float] = deque(maxlen=history)
        self._closes_1d: deque[float] = deque(maxlen=history)
        self._lows_1d: deque[float] = deque(maxlen=history)
        self._highs_1d: deque[float] = deque(maxlen=history)
        self._posture: dict | None = None
        self._last_recal_ns: int | None = None
        self._last_signal_ns: int | None = None
        self._last_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
        self._exit_pending = False
        apex = self._tier_notional_fraction("apex", 1.0)
        for band in BANDS:
            for scale in (1.0, float(config.risk_off_size_scale), float(config.mixed_size_scale)):
                if self._tier_notional_fraction(band, scale) > apex:
                    raise ValueError("every tier notional must be at most the apex full-size notional")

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
            "good_score": self.config.good_score,
            "apex_score": self.config.apex_score,
            "risk_off_size_scale": self.config.risk_off_size_scale,
            "mixed_size_scale": self.config.mixed_size_scale,
            "leverage_tiers": {
                band: float(getattr(self.config, f"leverage_tier_{band}")) for band in BANDS
            },
            "margin_pct_tiers": {
                band: float(getattr(self.config, f"margin_pct_tier_{band}")) for band in BANDS
            },
        }

    def _tier_sizing(self, band: str, size_scale: float) -> tuple[float, float]:
        """Source tier sizing: (ROE leverage capped by max_tier_leverage, margin pct)."""
        leverage, margin_pct = sizing_for(band, size_scale, self._scoring_inputs())
        return min(leverage, float(self.config.max_tier_leverage)), margin_pct

    def _tier_notional_fraction(self, band: str, size_scale: float) -> float:
        """Source notional as a fraction of equity: margin_pct / 100 x tier leverage."""
        leverage, margin_pct = self._tier_sizing(band, size_scale)
        return margin_pct / 100.0 * leverage

    def _size_multiplier(self, band: str, size_scale: float) -> float:
        """Dimensionless band weight relative to the apex full-size notional (<= 1)."""
        return self._tier_notional_fraction(band, size_scale) / self._tier_notional_fraction("apex", 1.0)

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
        if self._exit_pending and self._continue_exit():
            return
        if len(self._closes_4h) < 5 or len(self._closes_1d) < 2:
            return

        if not self.portfolio.is_flat(self.config.instrument_id):
            self._manage_open_position(bar)
            return

        self._maybe_rebuild_posture(bar)
        if self._posture is None:
            return

        if self._has_pending():
            return
        if self._recently_signaled(bar.ts_event):
            return
        if not self._can_enter(bar):
            return

        side = self._candidate_side()
        if side is None:
            return
        if side == "SHORT" and not self.config.allow_short:
            return

        scored = score_candidate(
            side,
            list(self._closes_1h),
            list(self._lows_1h),
            list(self._highs_1h),
            list(self._closes_4h),
            list(self._lows_4h),
            list(self._highs_4h),
            str(self._posture.get("preferred_side", "LONG")),
            self._scoring_inputs(),
        )
        if scored is None or scored["score"] < float(self.config.min_score):
            return

        band = band_for(scored["score"], self._scoring_inputs())
        if band is None:
            return

        size_scale = float(self._posture.get("size_scale", 1.0))
        roe_leverage, _ = self._tier_sizing(band, size_scale)
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        self._enter(
            order_side,
            bar.close.as_double(),
            roe_leverage,
            self._size_multiplier(band, size_scale),
            bar.ts_event,
        )

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_1h.append(close)
            self._lows_1h.append(low)
            self._highs_1h.append(high)
        elif self._is_trend_bar(bar):
            self._closes_4h.append(close)
            self._lows_4h.append(low)
            self._highs_4h.append(high)
        elif self._is_daily_bar(bar):
            self._closes_1d.append(close)
            self._lows_1d.append(low)
            self._highs_1d.append(high)

    def _maybe_rebuild_posture(self, bar: Bar) -> None:
        recal_ns = int(float(self.config.recalibration_hours) * 3_600_000_000_000)
        if self._last_recal_ns is not None and (bar.ts_event - self._last_recal_ns) < recal_ns:
            return

        pulse = pulse_stance_eth(
            list(self._closes_1d),
            list(self._lows_1d),
            list(self._highs_1d),
            list(self._closes_4h),
            list(self._lows_4h),
            list(self._highs_4h),
            self.config.trend_lookback,
        )
        self._posture = build_posture(pulse, self._scoring_inputs(), bar.ts_event / 1_000_000_000)
        self._last_recal_ns = bar.ts_event
        self.log.info(f"Gorilla posture: {self._posture['narrative']}")

    def _candidate_side(self) -> str | None:
        if self._posture is None:
            return None
        preferred = self._posture.get("preferred_side", "LONG")
        mode = self._posture.get("mode", "risk_on")
        if mode == "risk_on":
            return "LONG"
        if mode == "risk_off":
            return "SHORT"
        return preferred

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
        cooldown_ns = int(timedelta(hours=self.config.cooldown_hours).total_seconds() * 1_000_000_000)
        return (bar.ts_event - self._last_entry_ns) >= cooldown_ns

    def _manage_open_position(self, bar: Bar) -> None:
        if self._entry_price is None or self._entry_side is None:
            if self.portfolio.is_flat(self.config.instrument_id):
                self._clear_entry_state()
                return
            # Open position without known entry state (tier ROE leverage unknown, for
            # example after a restart): exit rather than hold unprotected.
            self._close_position("unknown_entry_state")
            return

        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_hours = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 3_600_000_000_000

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return

        if held_hours >= float(self.config.weak_peak_cut_hours):
            if self._peak_roe_pct < float(self.config.weak_peak_cut_roe_pct):
                self._close_position("weak_peak_cut")
                return

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return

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
        self.log.info(f"Closing Gorilla position: {reason}")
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

    def _enter(
        self,
        side: OrderSide,
        price: float,
        roe_leverage: float,
        size_multiplier: float,
        ts_event: int,
    ) -> None:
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
        self._entry_price = price
        self._entry_side = side
        self._entry_leverage = roe_leverage
        self._entry_ns = ts_event
        self._peak_roe_pct = 0.0
        self._last_signal_ns = ts_event
        self._last_entry_ns = ts_event
        self._entries_today += 1

    def _position_quantity(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                "strategy_size_multiplier": size_multiplier,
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
        self._lows_1h.clear()
        self._highs_1h.clear()
        self._closes_4h.clear()
        self._lows_4h.clear()
        self._highs_4h.clear()
        self._closes_1d.clear()
        self._lows_1d.clear()
        self._highs_1d.clear()
        self._posture = None
        self._last_recal_ns = None
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._exit_pending = False
        self._clear_entry_state()

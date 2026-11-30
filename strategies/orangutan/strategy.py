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

from strategies.orangutan.scoring import build_thesis
from strategies.orangutan.scoring import sizing_for


STRATEGY_SLUG = "orangutan"
BANDS = ("apex", "good", "base")


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Orangutan wide DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 100.0:
        return 80.0
    if peak_roe_pct >= 55.0:
        return 62.0
    if peak_roe_pct >= 25.0:
        return 40.0
    if peak_roe_pct >= 10.0:
        return 0.0
    return None


class OrangutanConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Weekly rotation rider ported from Senpi Orangutan (single-market Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 8.5
    good_score: PositiveFloat = 7.0
    apex_score: PositiveFloat = 8.5
    mixed_size_scale: PositiveFloat = 0.6
    max_tier_leverage: PositiveFloat = 5.0
    stop_loss_roe_pct: PositiveFloat = 20.0
    retrace_threshold_roe_pct: PositiveFloat = 9.0
    weak_peak_cut_hours: PositiveInt = 168
    weak_peak_min_roe_pct: PositiveFloat = 2.5
    recent_signal_ttl_seconds: PositiveInt = 86400
    cooldown_hours: PositiveInt = 24
    max_entries_per_day: PositiveInt = 2
    allow_short: bool = False
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class Orangutan(Strategy):
    """Single-asset ETH weekly rotation rider ported from Senpi Orangutan.

    Enters when 4-hour structure, 1-hour tape, 24-hour momentum, and daily
    trend align (replacing Senpi sector rotation and smart-money cohort lean).
    Exits follow Orangutan's wide DSL-only preset: 20% catastrophic stop, 9%
    phase-1 retrace, 7-day weak-peak cut, and a let-winners-run trailing ladder.

    Managed runtime contract: one netting position, no adds, no reversal. Openings
    go only through the shared capital-fraction decision with the Runtime exposure
    snapshot. Source sizing ``margin_pct x tier leverage`` of account equity (from the
    scoring tiers) maps to ``order_fraction`` (preset 0.80 = apex 16% x 5 at venue
    leverage 1) times a dimensionless ``strategy_size_multiplier`` equal to the band's
    source notional divided by the apex full-size notional (<= 1). The unused source
    fallbacks ``margin_pct``/``leverage`` are removed (``leverage`` is now the venue
    setting) and ``max_leverage`` is renamed ``max_tier_leverage``: the tier leverage
    survives only as the ROE leverage used by every exit threshold, and ROE is measured
    from the actual average fill. Every exit latches: cancel open orders and keep
    closing reduce-only until actually flat with no working orders. An open position
    with no known entry state (for example after a restart, when the tier ROE leverage
    is unknown) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, band multiplier,
    actual-fill ROE and exit latch.
    """

    def __init__(self, config: OrangutanConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.mixed_size_scale > 1.0:
            raise ValueError("mixed_size_scale must be <= 1")
        min_roe_leverage = min(self._tier_sizing_for(config, band, 1.0)[0] for band in BANDS)
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * max(1.0, min_roe_leverage):
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x the lowest tier leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = 30
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._daily_lows: deque[float] = deque(maxlen=history)
        self._daily_highs: deque[float] = deque(maxlen=history)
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

    @staticmethod
    def _tier_sizing_for(config, band: str, size_scale: float) -> tuple[float, float]:
        """Source tier sizing: (ROE leverage capped by max_tier_leverage, margin pct)."""
        leverage, margin_pct = sizing_for(band, size_scale, {})
        return min(leverage, float(config.max_tier_leverage)), margin_pct

    def _size_multiplier(self, roe_leverage: float, margin_pct: float) -> float:
        """Band notional (margin_pct / 100 x tier leverage) over the apex full-size notional."""
        apex_leverage, apex_margin = self._tier_sizing_for(self.config, "apex", 1.0)
        apex = apex_margin / 100.0 * apex_leverage
        return (margin_pct / 100.0 * roe_leverage) / apex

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
        if len(self._closes_1h) < 25 or len(self._closes_4h) < 6:
            return

        thesis = build_thesis(
            list(self._closes_1h),
            list(self._closes_4h),
            list(self._daily_lows),
            list(self._daily_highs),
            {
                "trend_lookback": self.config.trend_lookback,
                "min_score": self.config.min_score,
                "good_score": self.config.good_score,
                "apex_score": self.config.apex_score,
                "mixed_size_scale": self.config.mixed_size_scale,
                "allow_short": self.config.allow_short,
            },
        )

        if not self.portfolio.is_flat(self.config.instrument_id):
            self._manage_open_position(bar)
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
        roe_leverage = min(float(thesis["leverage"]), float(self.config.max_tier_leverage))
        margin_pct = float(thesis["margin_pct"])
        self._enter(
            side,
            bar.close.as_double(),
            roe_leverage,
            self._size_multiplier(roe_leverage, margin_pct),
            bar.ts_event,
        )

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_1h.append(close)
        elif self._is_trend_bar(bar):
            self._closes_4h.append(close)
        elif self._is_daily_bar(bar):
            self._daily_lows.append(low)
            self._daily_highs.append(high)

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

        if (
            held_hours >= float(self.config.weak_peak_cut_hours)
            and self._peak_roe_pct < float(self.config.weak_peak_min_roe_pct)
        ):
            self._close_position("weak_peak_cut")
            return

        if self._peak_roe_pct > 0.0 and roe_pct <= self._peak_roe_pct - float(self.config.retrace_threshold_roe_pct):
            self._close_position("phase1_retrace")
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
        self.log.info(f"Closing Orangutan position: {reason}")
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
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
        self._closes_1h.clear()
        self._closes_4h.clear()
        self._daily_lows.clear()
        self._daily_highs.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

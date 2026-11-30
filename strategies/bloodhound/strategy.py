from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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
from algorover_backtest_core.v3_snapshot import sizing_snapshot

from strategies.bloodhound.scoring import build_thesis
from strategies.bloodhound.scoring import margin_tier_pct


def _bar_to_candle(bar: Bar) -> dict[str, float]:
    return {
        "o": bar.open.as_double(),
        "h": bar.high.as_double(),
        "l": bar.low.as_double(),
        "c": bar.close.as_double(),
        "v": bar.volume.as_double(),
    }


class BloodhoundConfig(ManagedStrategyConfig, frozen=True):
    """Chart-pattern scanner adapted from Senpi Bloodhound for a single instrument."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    min_score: PositiveFloat = 6.0
    pivot_window: PositiveInt = 2
    min_candles: PositiveInt = 40
    level_tolerance_pct: PositiveFloat = 1.8
    min_pivot_separation: PositiveInt = 4
    max_pattern_age_bars: PositiveInt = 14
    min_pattern_depth_pct: PositiveFloat = 2.0
    good_depth_pct: PositiveFloat = 4.0
    min_structure_move_pct: PositiveFloat = 1.5
    require_confirmed: bool = True
    min_volume_ratio: PositiveFloat = 1.15
    signal_ttl_hours: PositiveInt = 6
    max_entries_per_day: PositiveInt = 4
    phase1_max_loss_pct: PositiveFloat = 16.0
    weak_peak_minutes: PositiveInt = 90
    weak_peak_min_roe_pct: PositiveFloat = 2.0
    use_weak_peak_cut: bool = True
    phase2_trigger_pct: PositiveFloat = 7.0
    phase2_lock_pct: PositiveFloat = 1.0
    phase2_mid_trigger_pct: PositiveFloat = 13.0
    phase2_mid_lock_pct: PositiveFloat = 30.0
    phase2_high_trigger_pct: PositiveFloat = 22.0
    phase2_high_lock_pct: PositiveFloat = 50.0
    phase2_tight_trigger_pct: PositiveFloat = 36.0
    phase2_tight_lock_pct: PositiveFloat = 65.0
    phase2_max_trigger_pct: PositiveFloat = 55.0
    phase2_max_lock_pct: PositiveFloat = 78.0
    allow_short: bool = True
    warmup_days: PositiveInt = 15


class Bloodhound(Strategy):
    """Chart-pattern recognition ported from Senpi Bloodhound.

    Scans hourly bars for double bottoms, double tops, and intact higher-high
    or lower-low structure, with 4-hour trend as conviction context. Entries
    require a confirmed neckline break and score above the configured floor.
    Exits use a simplified Senpi DSL ladder: hard stop, weak-peak cut, and
    trailing profit locks.
    """

    def __init__(self, config: BloodhoundConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if round(config.order_fraction * 1.5, 12) > config.max_total_exposure_fraction:
            raise ValueError("max_total_exposure_fraction must cover the maximum score tier")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.signal_composite = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite = self._resolve_bar_type(config.trend_bar_spec)
        history = config.min_candles + 20
        self._signal_bars: deque[Bar] = deque(maxlen=history)
        self._trend_bars: deque[Bar] = deque(maxlen=24)
        self._signaled: dict[str, int] = {}
        self._last_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._peak_roe_pct: float = 0.0

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def _scoring_inputs(self) -> dict[str, float | int | bool]:
        return {
            "pivotWindow": int(self.config.pivot_window),
            "minCandles": int(self.config.min_candles),
            "levelTolerancePct": float(self.config.level_tolerance_pct),
            "minPivotSeparation": int(self.config.min_pivot_separation),
            "maxPatternAgeBars": int(self.config.max_pattern_age_bars),
            "minPatternDepthPct": float(self.config.min_pattern_depth_pct),
            "goodDepthPct": float(self.config.good_depth_pct),
            "minStructureMovePct": float(self.config.min_structure_move_pct),
            "requireConfirmed": bool(self.config.require_confirmed),
            "minVolumeRatio": float(self.config.min_volume_ratio),
        }

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        composites: list[BarType] = []
        for composite in (self.signal_composite, self.trend_composite):
            if composite is not None and composite not in composites:
                composites.append(composite)

        if self.signal_composite is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        if composites:
            self.request_aggregated_bars(composites, start=start)
            for composite in composites:
                self.subscribe_bars(composite)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.signal_composite is not None and bar.bar_type == self.signal_composite

    def _is_trend_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite is not None and bar.bar_type == self.trend_composite

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        self._record_bar(bar)
        if not self._is_signal_bar(bar):
            return
        if len(self._signal_bars) < self.config.min_candles:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        self._prune_signaled(bar.ts_event)
        if self._manage_open_position(bar):
            return

        thesis = self._evaluate_thesis()
        if thesis is None:
            return
        if float(thesis["score"]) < float(self.config.min_score):
            return

        direction = thesis["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return
        if not self._can_enter(bar):
            return

        pattern = str(thesis["pattern"])
        if not self._pattern_available(pattern, bar.ts_event):
            return

        base_pct = float(self.config.order_fraction) * 100.0
        tier_pct = margin_tier_pct(float(thesis["score"]), base_pct)
        size_multiplier = tier_pct / base_pct
        leverage = float(self.config.leverage)
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        if not self._enter(side, bar.close.as_double(), size_multiplier):
            return
        self._signaled[pattern] = bar.ts_event
        self._last_entry_ns = bar.ts_event
        self._entries_today += 1
        self._entry_price = bar.close.as_double()
        self._entry_side = side
        self._entry_leverage = leverage
        self._peak_roe_pct = 0.0

    def _record_bar(self, bar: Bar) -> None:
        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
        elif self._is_signal_bar(bar):
            self._signal_bars.append(bar)

    def _evaluate_thesis(self) -> dict | None:
        coin = str(self.config.instrument_id.symbol)
        return build_thesis(
            coin,
            [_bar_to_candle(bar) for bar in self._signal_bars],
            [_bar_to_candle(bar) for bar in self._trend_bars],
            self._scoring_inputs(),
        )

    def _prune_signaled(self, ts_event: int) -> None:
        ttl_ns = int(timedelta(hours=self.config.signal_ttl_hours).total_seconds() * 1_000_000_000)
        self._signaled = {key: ts for key, ts in self._signaled.items() if ts_event - ts < ttl_ns * 4}

    def _pattern_available(self, pattern: str, ts_event: int) -> bool:
        previous = self._signaled.get(pattern)
        if previous is None:
            return True
        ttl_ns = int(timedelta(hours=self.config.signal_ttl_hours).total_seconds() * 1_000_000_000)
        return (ts_event - previous) >= ttl_ns

    def _can_enter(self, bar: Bar) -> bool:
        day = self.clock.utc_now().strftime("%Y-%m-%d")
        if self._entry_day != day:
            self._entry_day = day
            self._entries_today = 0
        return self._entries_today < self.config.max_entries_per_day

    def _manage_open_position(self, bar: Bar) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        if self._entry_price is None or self._entry_side is None:
            return False

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_minutes = (bar.ts_event - (self._last_entry_ns or bar.ts_event)) / 60_000_000_000

        if roe_pct <= -float(self.config.phase1_max_loss_pct):
            self._close_position("phase1_stop")
            return True

        if (
            self.config.use_weak_peak_cut
            and held_minutes >= self.config.weak_peak_minutes
            and roe_pct < self.config.weak_peak_min_roe_pct
        ):
            self._close_position("weak_peak")
            return True

        lock_pct = self._active_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        return True

    def _active_lock_pct(self, peak_roe_pct: float) -> float | None:
        if peak_roe_pct >= float(self.config.phase2_max_trigger_pct):
            return float(self.config.phase2_max_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_tight_trigger_pct):
            return float(self.config.phase2_tight_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_high_trigger_pct):
            return float(self.config.phase2_high_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_mid_trigger_pct):
            return float(self.config.phase2_mid_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_trigger_pct):
            return float(self.config.phase2_lock_pct)
        return None

    def _position_roe_pct(self, price: float) -> float:
        if self._entry_price is None or self._entry_price <= 0 or self._entry_side is None:
            return 0.0
        move_pct = (price - self._entry_price) / self._entry_price * 100.0
        if self._entry_side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * self._entry_leverage

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Bloodhound position: {reason}")
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_entry_state()

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._peak_roe_pct = 0.0

    def _enter(self, side: OrderSide, price: float, size_multiplier: float) -> bool:
        assert self.instrument is not None
        quantity = self._position_quantity(price, size_multiplier)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _position_quantity(self, price: float, size_multiplier: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                strategy_size_multiplier=size_multiplier,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bloodhound",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bloodhound",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
                "strategy_size_multiplier": size_multiplier,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if self.signal_composite is None:
            self.unsubscribe_bars(self.signal_bar_type)
        for composite in (self.signal_composite, self.trend_composite):
            if composite is not None:
                self.unsubscribe_bars(composite)

    def on_reset(self) -> None:
        self._signal_bars.clear()
        self._trend_bars.clear()
        self._signaled.clear()
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._clear_entry_state()

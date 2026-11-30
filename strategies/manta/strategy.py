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

from strategies.manta.scoring import build_thesis
from strategies.manta.scoring import margin_tier_pct


STRATEGY_SLUG = "manta"
# Largest score-tier size multiplier (source margin tiers: base, 1.25x, 1.5x).
MAX_TIER_MULTIPLIER = margin_tier_pct(float("inf"), 1.0)

def _bar_to_candle(bar: Bar) -> dict[str, float]:
    return {
        "o": bar.open.as_double(),
        "h": bar.high.as_double(),
        "l": bar.low.as_double(),
        "c": bar.close.as_double(),
        "v": bar.volume.as_double(),
    }


class MantaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Multi-timeframe structure strategy ported from Senpi Manta."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    h1_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    h4_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    min_score: PositiveFloat = 9.0
    pivot_window: PositiveInt = 2
    min_structure_step_pct: PositiveFloat = 0.15
    require_all_three: bool = True
    aoi_padding_pct: PositiveFloat = 0.12
    max_aoi_age_bars: PositiveInt = 30
    aoi_touch_window_bars: PositiveInt = 8
    pivot_window_15m: PositiveInt = 1
    trigger_lookback_bars: PositiveInt = 12
    min_displacement_pct: PositiveFloat = 0.08
    min_candles: PositiveInt = 20
    trigger_dedup_tolerance_pct: PositiveFloat = 0.15
    roe_leverage: PositiveFloat = 4.0
    cooldown_minutes: PositiveInt = 120
    phase1_max_loss_pct: PositiveFloat = 12.0
    weak_peak_minutes: PositiveInt = 90
    weak_peak_min_roe_pct: PositiveFloat = 1.5
    use_weak_peak_cut: bool = True
    phase2_trigger_pct: PositiveFloat = 10.0
    phase2_lock_pct: PositiveFloat = 30.0
    phase2_mid_trigger_pct: PositiveFloat = 18.0
    phase2_mid_lock_pct: PositiveFloat = 50.0
    phase2_tight_trigger_pct: PositiveFloat = 30.0
    phase2_tight_lock_pct: PositiveFloat = 65.0
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.4
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class Manta(Strategy):
    """Top-down multi-timeframe structure trading ported from Senpi Manta.

    Daily, 4-hour, and 1-hour bars must agree on trend bias. The 4-hour chart
    marks the area of interest, and a 15-minute structure break inside that
    zone triggers entry. Exits use a simplified Senpi DSL ladder: stop loss,
    weak-peak cut, and trailing profit locks.

    Managed runtime contract: one netting position, no adds, no reversal. Openings go
    only through the shared capital-fraction decision with the Runtime exposure snapshot.
    The source ``balance x margin_pct x leverage`` sizing (10% x 4 = notional 0.4 of
    equity in the default preset) maps to ``order_fraction`` at venue leverage 1; the
    source score tiers (1x, 1.25x at score 8, 1.5x at score 9) become a bounded
    ``strategy_size_multiplier`` and ``order_fraction x 1.5`` must fit the envelope. The
    source leverage survives only as ``roe_leverage``, which scales price moves into the
    ROE used by every exit threshold. ROE is measured from the actual average fill. Every
    exit latches: cancel open orders and keep closing reduce-only until actually flat with
    no working orders. An open position with no known entry state (for example after a
    restart) is closed instead of being held or added to.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, roe_leverage split,
    tier multiplier, actual-fill ROE, restart protection and exit latch.
    """

    def __init__(self, config: MantaConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_TIER_MULTIPLIER > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max score-tier multiplier exceeds exposure envelope")
        if config.roe_leverage < 1.0:
            raise ValueError("roe_leverage must be >= 1")
        if not 0.1 <= config.phase1_max_loss_pct < 100.0 * config.roe_leverage:
            raise ValueError("phase1_max_loss_pct must be at least 0.1 and below 100 x roe_leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.signal_composite = self._resolve_bar_type(config.signal_bar_spec)
        self.h1_bar_type, self.h1_composite = self._resolve_bar_type(config.h1_bar_spec)
        self.h4_bar_type, self.h4_composite = self._resolve_bar_type(config.h4_bar_spec)
        self.daily_bar_type, self.daily_composite = self._resolve_bar_type(config.daily_bar_spec)
        history = max(config.min_candles + config.trigger_lookback_bars + 5, 120)
        self._m15_bars: deque[Bar] = deque(maxlen=history)
        self._h1_bars: deque[Bar] = deque(maxlen=config.min_candles + 5)
        self._h4_bars: deque[Bar] = deque(maxlen=config.min_candles + 5)
        self._daily_bars: deque[Bar] = deque(maxlen=config.min_candles + 5)
        self._last_trigger_level: float | None = None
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

    def _scoring_inputs(self) -> dict[str, float | int | bool]:
        return {
            "pivotWindow": int(self.config.pivot_window),
            "minStructureStepPct": float(self.config.min_structure_step_pct),
            "requireAllThree": bool(self.config.require_all_three),
            "aoiPaddingPct": float(self.config.aoi_padding_pct),
            "maxAoiAgeBars": int(self.config.max_aoi_age_bars),
            "aoiTouchWindowBars": int(self.config.aoi_touch_window_bars),
            "pivotWindow15m": int(self.config.pivot_window_15m),
            "triggerLookbackBars": int(self.config.trigger_lookback_bars),
            "minDisplacementPct": float(self.config.min_displacement_pct),
            "minCandles": int(self.config.min_candles),
        }

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        composites: list[BarType] = []
        for composite in (
            self.signal_composite,
            self.h1_composite,
            self.h4_composite,
            self.daily_composite,
        ):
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

    def _is_h1_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.h1_bar_type:
            return True
        return self.h1_composite is not None and bar.bar_type == self.h1_composite

    def _is_h4_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.h4_bar_type:
            return True
        return self.h4_composite is not None and bar.bar_type == self.h4_composite

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite is not None and bar.bar_type == self.daily_composite

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        self._record_bar(bar)
        if not self._is_signal_bar(bar):
            return
        if len(self._m15_bars) < self.config.min_candles:
            return
        if self._exit_pending and self._continue_exit():
            return
        if self._has_pending():
            return

        if self._manage_open_position(bar):
            return

        thesis = self._evaluate_thesis()
        if thesis is None:
            return
        if not self._cooldown_clear(bar):
            return

        direction = thesis["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return

        trigger_level = float(thesis["trigger_level"])
        if self._is_duplicate_trigger(trigger_level):
            return

        size_multiplier = margin_tier_pct(float(thesis["score"]), 1.0)
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        submitted = self._enter(side, bar.close.as_double(), size_multiplier)
        # Source behaviour: trigger dedup and cooldown advance on every qualified signal.
        self._last_trigger_level = trigger_level
        self._last_entry_ns = bar.ts_event
        if submitted:
            self._entry_price = bar.close.as_double()
            self._entry_side = side
            self._entry_leverage = float(self.config.roe_leverage)
            self._peak_roe_pct = 0.0

    def _record_bar(self, bar: Bar) -> None:
        if self._is_daily_bar(bar):
            self._daily_bars.append(bar)
        elif self._is_h4_bar(bar):
            self._h4_bars.append(bar)
        elif self._is_h1_bar(bar):
            self._h1_bars.append(bar)
        elif self._is_signal_bar(bar):
            self._m15_bars.append(bar)

    def _evaluate_thesis(self) -> dict | None:
        if len(self._daily_bars) < self.config.min_candles:
            return None
        if len(self._h4_bars) < self.config.min_candles:
            return None
        if len(self._h1_bars) < self.config.min_candles:
            return None

        coin = str(self.config.instrument_id.symbol)
        thesis = build_thesis(
            coin,
            [_bar_to_candle(bar) for bar in self._daily_bars],
            [_bar_to_candle(bar) for bar in self._h4_bars],
            [_bar_to_candle(bar) for bar in self._h1_bars],
            [_bar_to_candle(bar) for bar in self._m15_bars],
            self._scoring_inputs(),
        )
        if thesis is None:
            return None
        if float(thesis["score"]) < float(self.config.min_score):
            return None
        return thesis

    def _is_duplicate_trigger(self, trigger_level: float) -> bool:
        previous = self._last_trigger_level
        if previous is None or previous <= 0 or trigger_level <= 0:
            return False
        tolerance = float(self.config.trigger_dedup_tolerance_pct)
        return abs(trigger_level - previous) / previous * 100.0 < tolerance

    def _cooldown_clear(self, bar: Bar) -> bool:
        if self._last_entry_ns is None:
            return True
        elapsed = bar.ts_event - self._last_entry_ns
        cooldown_ns = self.config.cooldown_minutes * 60 * 1_000_000_000
        return elapsed >= cooldown_ns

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
        if peak_roe_pct >= float(self.config.phase2_tight_trigger_pct):
            return float(self.config.phase2_tight_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_mid_trigger_pct):
            return float(self.config.phase2_mid_lock_pct)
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

    def _position_roe_pct(self, price: float) -> float:
        entry = self._average_entry_price()
        if entry is None or entry <= 0 or self._entry_side is None:
            return 0.0
        move_pct = (price - entry) / entry * 100.0
        if self._entry_side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * self._entry_leverage

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Manta position: {reason}")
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
        self._peak_roe_pct = 0.0

    def _enter(self, side: OrderSide, price: float, size_multiplier: float = 1.0) -> bool:
        assert self.instrument is not None
        quantity = self._position_quantity(price, strategy_size_multiplier=size_multiplier)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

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
                     "strategy_size_multiplier": strategy_size_multiplier,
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
        if self.signal_composite is None:
            self.unsubscribe_bars(self.signal_bar_type)
        for composite in (
            self.signal_composite,
            self.h1_composite,
            self.h4_composite,
            self.daily_composite,
        ):
            if composite is not None:
                self.unsubscribe_bars(composite)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._m15_bars.clear()
        self._h1_bars.clear()
        self._h4_bars.clear()
        self._daily_bars.clear()
        self._last_trigger_level = None
        self._last_entry_ns = None
        self._clear_entry_state()

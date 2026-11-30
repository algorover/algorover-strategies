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

from strategies.stag.scoring import build_thesis
from strategies.stag.scoring import trend_structure


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Stag parabolic_runner DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 250.0:
        return 85.0
    if peak_roe_pct >= 120.0:
        return 72.0
    if peak_roe_pct >= 60.0:
        return 55.0
    if peak_roe_pct >= 30.0:
        return 30.0
    if peak_roe_pct >= 15.0:
        return 0.0
    return None


STRATEGY_SLUG = "stag"


class StagConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Parabolic-run hunter ported from Senpi Stag."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    sma_period: PositiveInt = 200
    trend_lookback_bars: PositiveInt = 42
    accel_lookback_bars: PositiveInt = 24
    fresh_high_bars: PositiveInt = 12
    min_trend_pct: PositiveFloat = 25.0
    strong_trend_pct: PositiveFloat = 40.0
    vol_recent_bars: PositiveInt = 6
    vol_baseline_bars: PositiveInt = 42
    vol_surge_ratio: PositiveFloat = 1.5
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 5.0
    roe_leverage: PositiveFloat = 3.0
    stop_loss_roe_pct: PositiveFloat = 25.0
    retrace_threshold_pct: PositiveFloat = 18.0
    consecutive_breaches: PositiveInt = 2
    max_hold_hours: PositiveInt = 336
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_hours: PositiveInt = 24
    max_entries_per_day: PositiveInt = 1
    allow_short: bool = False
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.75
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.9


class Stag(Strategy):
    """Single-asset parabolic-run hunter ported from Senpi Stag.

    Enters long when structural trend, strength, volume surge, and acceleration
    align and 4-hour plus daily structure confirm direction (replacing Senpi's
    smart-money gate). Exits use Stag's wide parabolic_runner DSL-style trailing
    ladder with a 25% catastrophic stop and a 14-day hard timeout.

    Strategy Refactor V3 (2026-09-26): the source account-balance sizing
    ``margin_pct`` 25% x ``leverage`` 3 (0.75 of balance at venue leverage 1) maps to
    ``order_fraction`` 0.75 at managed leverage 1, and every opening order goes through
    the shared decision with the Runtime exposure snapshot. ROE thresholds keep the
    source 3x scale through ``roe_leverage`` (ROE = price move x 3). After a restart
    without entry state the position is rebuilt from the actual average fill and open
    time; without a strategy position record it is closed. Every exit latches cancel +
    reduce-only close until flat with nothing pending.
    """

    def __init__(self, config: StagConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * config.roe_leverage:
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x roe_leverage")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = max(config.sma_period, config.trend_lookback_bars, config.vol_baseline_bars) + 10
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._volumes_4h: deque[float] = deque(maxlen=history)
        self._lows_4h: deque[float] = deque(maxlen=history)
        self._highs_4h: deque[float] = deque(maxlen=history)
        self._daily_lows: deque[float] = deque(maxlen=history)
        self._daily_highs: deque[float] = deque(maxlen=history)
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
        self._retrace_breach_count: int = 0
        self._last_signal_ns: int | None = None
        self._last_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None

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

        if self._is_daily_bar(bar):
            self._append_bar(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        thesis = build_thesis(
            list(self._closes_4h),
            list(self._volumes_4h),
            list(self._lows_4h),
            list(self._highs_4h),
            list(self._daily_lows),
            list(self._daily_highs),
            {
                "sma_period": self.config.sma_period,
                "trend_lookback_bars": self.config.trend_lookback_bars,
                "accel_lookback_bars": self.config.accel_lookback_bars,
                "fresh_high_bars": self.config.fresh_high_bars,
                "min_trend_pct": self.config.min_trend_pct,
                "strong_trend_pct": self.config.strong_trend_pct,
                "vol_recent_bars": self.config.vol_recent_bars,
                "vol_baseline_bars": self.config.vol_baseline_bars,
                "vol_surge_ratio": self.config.vol_surge_ratio,
                "trend_lookback": self.config.trend_lookback,
                "min_score": self.config.min_score,
            },
        )

        iid = self.config.instrument_id
        in_position = not self.portfolio.is_flat(iid)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position:
            self._manage_open_position(bar, thesis)
            return

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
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
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_4h.append(close)
            self._volumes_4h.append(bar.volume.as_double())
            self._lows_4h.append(low)
            self._highs_4h.append(high)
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

    def _manage_open_position(self, bar: Bar, thesis: dict | None) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        if (self._entry_price is None or self._entry_side is None) and not self._restore_entry_state():
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._close_position("unrecorded_position")
            return True

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_hours = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 3_600_000_000_000

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        if held_hours >= float(self.config.max_hold_hours):
            self._close_position("hard_timeout")
            return True

        if self._peak_roe_pct > 0.0 and roe_pct < self._peak_roe_pct - float(self.config.retrace_threshold_pct):
            self._retrace_breach_count += 1
        else:
            self._retrace_breach_count = 0

        if self._retrace_breach_count >= int(self.config.consecutive_breaches):
            self._close_position("phase1_retrace")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        if len(self._lows_4h) >= self.config.trend_lookback:
            trend_4h, _ = trend_structure(
                list(self._lows_4h),
                list(self._highs_4h),
                self.config.trend_lookback,
            )
            if self._entry_side == OrderSide.BUY and trend_4h != "BULLISH":
                self._close_position("trend_flip")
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
        if self._entry_price is not None:
            return self._entry_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _restore_entry_state(self) -> bool:
        """Rebuild ROE state from the actual strategy position after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        position = positions[0]
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._entry_side = OrderSide.BUY if position.is_long else OrderSide.SELL
        self._entry_leverage = float(self.config.roe_leverage)
        self._entry_ns = int(position.ts_opened)
        self._peak_roe_pct = 0.0
        self._retrace_breach_count = 0
        return True

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Stag position: {reason}")
        self._clear_entry_state()
        self._latch_exit(True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0
        self._retrace_breach_count = 0

    def _enter(
        self,
        side: OrderSide,
        price: float,
        leverage: float,
        ts_event: int,
    ) -> None:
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
        self._retrace_breach_count = 0
        self._last_signal_ns = ts_event
        self._last_entry_ns = ts_event
        self._entries_today += 1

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
        for bar_type in (
            self.composite_bar_type,
            self.daily_composite_bar_type,
            self.signal_bar_type,
            self.daily_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._closes_4h.clear()
        self._volumes_4h.clear()
        self._lows_4h.clear()
        self._highs_4h.clear()
        self._daily_lows.clear()
        self._daily_highs.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._exit_pending = False

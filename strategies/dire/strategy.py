from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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

from strategies.dire.scoring import build_thesis
from strategies.dire.scoring import trend_structure


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Dire DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 50.0:
        return 90.0
    if peak_roe_pct >= 35.0:
        return 80.0
    if peak_roe_pct >= 20.0:
        return 70.0
    if peak_roe_pct >= 8.0:
        return 50.0
    if peak_roe_pct >= 5.0:
        return 35.0
    return None


class DireConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """4TF news-momentum specialist ported from Senpi Dire (ETH single-market Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "5-MINUTE-LAST-INTERNAL"
    fifteen_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    hourly_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 8.0
    require_all_confirmations: bool = True
    quiet_hours_start_utc: int = 0
    quiet_hours_end_utc: int = 4
    quiet_hours_apex_bypass_score: PositiveFloat = 12.0
    volume_spike_threshold: PositiveFloat = 2.5
    volume_spike_strong_threshold: PositiveFloat = 5.0
    price_cleanliness_max_wick_pct: PositiveFloat = 1.5
    price_cleanliness_lookback_minutes: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.31
    stop_loss_roe_pct: PositiveFloat = 20.0
    recent_signal_ttl_seconds: PositiveInt = 7200
    cooldown_minutes: PositiveInt = 60
    max_entries_per_day: PositiveInt = 2
    allow_short: bool = False
    warmup_days: PositiveInt = 10


class Dire(Strategy):
    """Single-asset ETH 4TF news-momentum specialist ported from Senpi Dire.

    Enters when 5m/15m/1h/4h trends all align with volume spike, price cleanliness,
    and volume-velocity proxy, using 4-hour plus daily structure replacing Senpi's
    smart-money premium gate. Exits use Dire's oil-tuned DSL trailing ladder with
    a 20% catastrophic stop and no hard timeout.
    """

    def __init__(self, config: DireConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0 < config.stop_loss_roe_pct < 100:
            raise ValueError("stop_loss_roe_pct must be between 0 and 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.fifteen_bar_type, self.fifteen_composite_bar_type = self._resolve_bar_type(config.fifteen_bar_spec)
        self.hourly_bar_type, self.hourly_composite_bar_type = self._resolve_bar_type(config.hourly_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 30
        self._closes_5m: deque[float] = deque(maxlen=history)
        self._opens_5m: deque[float] = deque(maxlen=history)
        self._highs_5m: deque[float] = deque(maxlen=history)
        self._lows_5m: deque[float] = deque(maxlen=history)
        self._closes_15m: deque[float] = deque(maxlen=history)
        self._volumes_15m: deque[float] = deque(maxlen=history)
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._volumes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._trend_lows: deque[float] = deque(maxlen=history)
        self._trend_highs: deque[float] = deque(maxlen=history)
        self._daily_lows: deque[float] = deque(maxlen=history)
        self._daily_highs: deque[float] = deque(maxlen=history)
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_margin_pct: float = 25.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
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

        for bar_type, composite in (
            (self.fifteen_bar_type, self.fifteen_composite_bar_type),
            (self.hourly_bar_type, self.hourly_composite_bar_type),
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

    def _is_fifteen_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.fifteen_bar_type:
            return True
        return self.fifteen_composite_bar_type is not None and bar.bar_type == self.fifteen_composite_bar_type

    def _is_hourly_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.hourly_bar_type:
            return True
        return self.hourly_composite_bar_type is not None and bar.bar_type == self.hourly_composite_bar_type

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

        if self._is_fifteen_bar(bar) or self._is_hourly_bar(bar) or self._is_trend_bar(bar) or self._is_daily_bar(bar):
            self._append_bar(bar)
            if self._is_trend_bar(bar):
                self._maybe_exit_on_trend(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        flat = self.portfolio.is_flat(self.config.instrument_id)
        if self._exit_pending:
            if not flat:
                self._close_position("exit_pending")
            elif not self._has_pending():
                self._clear_entry_state()
                self._exit_pending = False
            return
        if not flat:
            self._manage_open_position(bar, None)
            if self._exit_pending:
                return
        if len(self._closes_5m) < 8 or len(self._closes_15m) < 8 or len(self._closes_1h) < 5 or len(self._closes_4h) < 5:
            return

        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        thesis = build_thesis(
            list(self._closes_5m),
            list(self._opens_5m),
            list(self._highs_5m),
            list(self._lows_5m),
            list(self._closes_15m),
            list(self._volumes_15m),
            list(self._closes_1h),
            list(self._volumes_1h),
            list(self._closes_4h),
            list(self._trend_lows),
            list(self._trend_highs),
            list(self._daily_lows),
            list(self._daily_highs),
            hour,
            {
                "min_score": self.config.min_score,
                "require_all_confirmations": self.config.require_all_confirmations,
                "quiet_hours_start_utc": self.config.quiet_hours_start_utc,
                "quiet_hours_end_utc": self.config.quiet_hours_end_utc,
                "quiet_hours_apex_bypass_score": self.config.quiet_hours_apex_bypass_score,
                "trend_lookback": self.config.trend_lookback,
                "volume_spike_threshold": self.config.volume_spike_threshold,
                "volume_spike_strong_threshold": self.config.volume_spike_strong_threshold,
                "price_cleanliness_max_wick_pct": self.config.price_cleanliness_max_wick_pct,
                "price_cleanliness_lookback_minutes": self.config.price_cleanliness_lookback_minutes,
            },
        )

        if not self.portfolio.is_flat(self.config.instrument_id):
            if self._manage_open_position(bar, thesis):
                return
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
        leverage = float(self.config.leverage) * min(float(thesis.get("leverage", 0.0)), 10.0) / 10.0
        margin_pct = min(float(thesis.get("margin_pct", 25.0)), 30.0)
        self._enter(side, bar.close.as_double(), leverage, margin_pct, bar.ts_event)

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_5m.append(close)
            self._opens_5m.append(bar.open.as_double())
            self._highs_5m.append(high)
            self._lows_5m.append(low)
        elif self._is_fifteen_bar(bar):
            self._closes_15m.append(close)
            self._volumes_15m.append(bar.volume.as_double())
        elif self._is_hourly_bar(bar):
            self._closes_1h.append(close)
            self._volumes_1h.append(bar.volume.as_double())
        elif self._is_trend_bar(bar):
            self._closes_4h.append(close)
            self._trend_lows.append(low)
            self._trend_highs.append(high)
        elif self._is_daily_bar(bar):
            self._daily_lows.append(low)
            self._daily_highs.append(high)

    def _maybe_exit_on_trend(self, bar: Bar) -> None:
        if len(self._trend_lows) < self.config.trend_lookback:
            return
        trend_4h, _ = trend_structure(
            list(self._trend_lows),
            list(self._trend_highs),
            self.config.trend_lookback,
        )
        if self.portfolio.is_net_long(self.config.instrument_id):
            if trend_4h != "BULLISH":
                self._close_position("trend_flip")
        elif self.portfolio.is_net_short(self.config.instrument_id):
            if trend_4h != "BEARISH":
                self._close_position("trend_flip")

    def _recently_signaled(self, ts_event: int) -> bool:
        if self._last_signal_ns is None:
            return False
        ttl_ns = int(self.config.recent_signal_ttl_seconds) * 1_000_000_000
        return (ts_event - self._last_signal_ns) < ttl_ns

    def _can_enter(self, bar: Bar) -> bool:
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d")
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
            else:
                self._close_position("missing_entry_state")
            return False

        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        if thesis is not None:
            if self._entry_side == OrderSide.BUY and thesis["direction"] == "SHORT":
                self._close_position("opposite_signal")
                return True
            if self._entry_side == OrderSide.SELL and thesis["direction"] == "LONG":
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
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return self._entry_price
        return float(positions[0].avg_px_open)

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Dire position: {reason}")
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_margin_pct = 25.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0

    def _enter(
        self,
        side: OrderSide,
        price: float,
        leverage: float,
        margin_pct: float,
        ts_event: int,
    ) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, strategy_size_multiplier=(leverage / float(self.config.leverage)) * (margin_pct / 30.0))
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
        self._entry_margin_pct = margin_pct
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
                strategy_size_multiplier=min(strategy_size_multiplier, 1.0),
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
                strategy_slug="dire", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dire", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                    or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (
            self.composite_bar_type,
            self.fifteen_composite_bar_type,
            self.hourly_composite_bar_type,
            self.trend_composite_bar_type,
            self.daily_composite_bar_type,
            self.signal_bar_type,
            self.fifteen_bar_type,
            self.hourly_bar_type,
            self.trend_bar_type,
            self.daily_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes_5m.clear()
        self._opens_5m.clear()
        self._highs_5m.clear()
        self._lows_5m.clear()
        self._closes_15m.clear()
        self._volumes_15m.clear()
        self._closes_1h.clear()
        self._volumes_1h.clear()
        self._closes_4h.clear()
        self._trend_lows.clear()
        self._trend_highs.clear()
        self._daily_lows.clear()
        self._daily_highs.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.grizzly.scoring import build_thesis
from strategies.grizzly.scoring import trend_structure


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Grizzly DSL phase-2 ladder (ported from Senpi runtime.yaml v5.9)."""
    if peak_roe_pct >= 50.0:
        return 94.0
    if peak_roe_pct >= 30.0:
        return 90.0
    if peak_roe_pct >= 20.0:
        return 80.0
    if peak_roe_pct >= 15.0:
        return 65.0
    if peak_roe_pct >= 8.0:
        return 45.0
    if peak_roe_pct >= 5.0:
        return 35.0
    return None


class GrizzlyConfig(StrategyConfig, frozen=True):
    """BTC alpha hunter ported from Senpi Grizzly (ETH single-market Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "5-MINUTE-LAST-INTERNAL"
    fifteen_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    hourly_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_trend_strength_4h: PositiveFloat = 0.75
    min_mom_15m_pct: PositiveFloat = 0.05
    rsi_max_long: PositiveFloat = 70.0
    rsi_min_short: PositiveFloat = 30.0
    strong_4h_pct: PositiveFloat = 2.0
    move_exhaustion_pct: PositiveFloat = 2.5
    move_tiring_pct: PositiveFloat = 1.5
    min_vol_ratio: PositiveFloat = 1.1
    macro_vrecovery_distance_pct: PositiveFloat = 1.25
    min_score: PositiveFloat = 8.0
    require_all_confirmations: bool = True
    quiet_hours_start_utc: int = 0
    quiet_hours_end_utc: int = 4
    quiet_hours_apex_bypass_score: PositiveFloat = 14.0
    margin_pct: PositiveFloat = 50.0
    leverage: PositiveFloat = 7.0
    max_leverage: PositiveFloat = 10.0
    stop_loss_roe_pct: PositiveFloat = 20.0
    recent_signal_ttl_seconds: PositiveInt = 3600
    cooldown_minutes: PositiveInt = 60
    max_entries_per_day: PositiveInt = 6
    allow_short: bool = False
    warmup_days: PositiveInt = 10


class Grizzly(Strategy):
    """Single-asset ETH alpha hunter ported from Senpi Grizzly.

    Enters when 4-hour and 1-hour trend structure agree, 15-minute momentum
    confirms, the macro V-recovery gate passes, and daily structure aligns
    (replacing Senpi's smart-money lean). Exits use Grizzly's wide DSL-style
    trailing ladder with a 20% catastrophic stop and no hard timeout.
    """

    def __init__(self, config: GrizzlyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.fifteen_bar_type, self.fifteen_composite_bar_type = self._resolve_bar_type(config.fifteen_bar_spec)
        self.hourly_bar_type, self.hourly_composite_bar_type = self._resolve_bar_type(config.hourly_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 30
        self._closes_5m: deque[float] = deque(maxlen=history)
        self._closes_15m: deque[float] = deque(maxlen=history)
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._lows_1h: deque[float] = deque(maxlen=history)
        self._highs_1h: deque[float] = deque(maxlen=history)
        self._trend_lows: deque[float] = deque(maxlen=history)
        self._trend_highs: deque[float] = deque(maxlen=history)
        self._daily_lows: deque[float] = deque(maxlen=history)
        self._daily_highs: deque[float] = deque(maxlen=history)
        self._volumes_1h: deque[float] = deque(maxlen=history)
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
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

        if self.composite_bar_type is not None:
            aggregated_types.append(self.composite_bar_type)

        for bar_type, composite in (
            (self.fifteen_bar_type, self.fifteen_composite_bar_type),
            (self.hourly_bar_type, self.hourly_composite_bar_type),
            (self.trend_bar_type, self.trend_composite_bar_type),
            (self.daily_bar_type, self.daily_composite_bar_type),
        ):
            if composite is not None and composite not in aggregated_types:
                aggregated_types.append(composite)

        if aggregated_types:
            self.request_aggregated_bars(
                aggregated_types,
                start=start,
                include_external_data=True,
                update_subscriptions=True,
                callback=self._subscribe_bars_after_warmup,
            )
        else:
            self.request_bars(
                self.signal_bar_type,
                start=start,
                callback=self._subscribe_bars_after_warmup,
            )

    def _subscribe_bars_after_warmup(self, _request_id) -> None:
        bar_types = (
            self.composite_bar_type or self.signal_bar_type,
            self.fifteen_composite_bar_type or self.fifteen_bar_type,
            self.hourly_composite_bar_type or self.hourly_bar_type,
            self.trend_composite_bar_type or self.trend_bar_type,
            self.daily_composite_bar_type or self.daily_bar_type,
        )
        for bar_type in dict.fromkeys(bar_types):
            self.subscribe_bars(bar_type)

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
        if len(self._closes_5m) < 12 or len(self._closes_15m) < 8 or len(self._closes_1h) < 24 or len(self._closes_4h) < 6:
            return

        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        thesis = build_thesis(
            list(self._closes_5m),
            list(self._closes_15m),
            list(self._closes_1h),
            list(self._closes_4h),
            list(self._lows_1h),
            list(self._highs_1h),
            list(self._trend_lows),
            list(self._trend_highs),
            list(self._daily_lows),
            list(self._daily_highs),
            list(self._volumes_1h),
            hour,
            {
                "trend_lookback": self.config.trend_lookback,
                "min_trend_strength_4h": self.config.min_trend_strength_4h,
                "min_mom_15m_pct": self.config.min_mom_15m_pct,
                "rsi_max_long": self.config.rsi_max_long,
                "rsi_min_short": self.config.rsi_min_short,
                "strong_4h_pct": self.config.strong_4h_pct,
                "move_exhaustion_pct": self.config.move_exhaustion_pct,
                "move_tiring_pct": self.config.move_tiring_pct,
                "min_vol_ratio": self.config.min_vol_ratio,
                "macro_vrecovery_distance_pct": self.config.macro_vrecovery_distance_pct,
                "min_score": self.config.min_score,
                "require_all_confirmations": self.config.require_all_confirmations,
                "quiet_hours_start_utc": self.config.quiet_hours_start_utc,
                "quiet_hours_end_utc": self.config.quiet_hours_end_utc,
                "quiet_hours_apex_bypass_score": self.config.quiet_hours_apex_bypass_score,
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
        leverage = min(float(thesis.get("leverage", self.config.leverage)), float(self.config.max_leverage))
        self._enter(side, bar.close.as_double(), leverage, bar.ts_event)

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_5m.append(close)
        elif self._is_fifteen_bar(bar):
            self._closes_15m.append(close)
        elif self._is_hourly_bar(bar):
            self._closes_1h.append(close)
            self._lows_1h.append(low)
            self._highs_1h.append(high)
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
        day = self.clock.utc_now().strftime("%Y-%m-%d")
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
        if self._entry_price is not None:
            return self._entry_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Grizzly position: {reason}")
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_entry_state()

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0

    def _enter(self, side: OrderSide, price: float, leverage: float, ts_event: int) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, leverage)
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

    def _position_quantity(self, price: float, leverage: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None

        equity = balance.as_double()
        multiplier = float(self.instrument.multiplier)
        notional = equity * (float(self.config.margin_pct) / 100.0) * leverage
        raw_qty = notional / (price * multiplier)
        try:
            return self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_qty}")
            return None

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
        self._closes_5m.clear()
        self._closes_15m.clear()
        self._closes_1h.clear()
        self._closes_4h.clear()
        self._lows_1h.clear()
        self._highs_1h.clear()
        self._trend_lows.clear()
        self._trend_highs.clear()
        self._daily_lows.clear()
        self._daily_highs.clear()
        self._volumes_1h.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

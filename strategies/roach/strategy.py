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

from strategies.roach.scoring import build_market_snapshot
from strategies.roach.scoring import build_thesis


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Roach v2.1 DSL phase-2 ratchet ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 20.0:
        return 85.0
    if peak_roe_pct >= 15.0:
        return 75.0
    if peak_roe_pct >= 10.0:
        return 55.0
    if peak_roe_pct >= 5.0:
        return 40.0
    return None


class RoachConfig(StrategyConfig, frozen=True):
    """Striker rank-jump sniper ported from Senpi Roach (ETH single-market Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    hourly_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    scan_history_len: PositiveInt = 60
    min_score: PositiveFloat = 4.0
    min_reasons: PositiveInt = 2
    min_rank_jump: PositiveInt = 8
    min_prev_rank: PositiveInt = 18
    min_vol_ratio: PositiveFloat = 1.2
    min_cc_15m: PositiveFloat = 0.05
    min_price_1h_align_pct: PositiveFloat = 0.1
    min_velocity_override: PositiveFloat = 5.0
    min_velocity_floor: float = 0.0
    use_top_rank_cutoff: bool = False
    margin_pct: PositiveFloat = 25.0
    leverage: PositiveFloat = 7.0
    max_leverage: PositiveFloat = 7.0
    stop_loss_roe_pct: PositiveFloat = 18.0
    hard_timeout_minutes: PositiveInt = 120
    weak_peak_minutes: PositiveInt = 45
    weak_peak_min_roe_pct: PositiveFloat = 3.0
    dead_weight_minutes: PositiveInt = 25
    use_weak_peak_cut: bool = True
    use_dead_weight_cut: bool = True
    recent_signal_ttl_seconds: PositiveInt = 270
    cooldown_hours: PositiveInt = 2
    max_entries_per_day: PositiveInt = 6
    allow_short: bool = False
    warmup_days: PositiveInt = 10


class Roach(Strategy):
    """Single-asset ETH striker sniper ported from Senpi Roach.

    Detects violent synthetic momentum rank jumps (replacing Senpi's smart-money
    leaderboard), gates on 4-hour trend alignment, 15-minute freshness, 1-hour
    price confirmation, and volume spikes, then strikes at fixed 7x leverage.
    Exits use Roach's patient DSL ratchet with 120-minute hard timeout.
    """

    def __init__(self, config: RoachConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.hourly_bar_type, self.hourly_composite_bar_type = self._resolve_bar_type(config.hourly_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        history = config.scan_history_len + 10
        self._closes_15m: deque[float] = deque(maxlen=history)
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._volumes_1h: deque[float] = deque(maxlen=history)
        self._scan_history: deque[dict] = deque(maxlen=config.scan_history_len)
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

        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            aggregated_types.append(self.composite_bar_type)
            self.subscribe_bars(self.composite_bar_type)

        for bar_type, composite in (
            (self.hourly_bar_type, self.hourly_composite_bar_type),
            (self.trend_bar_type, self.trend_composite_bar_type),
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

    def _is_hourly_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.hourly_bar_type:
            return True
        return self.hourly_composite_bar_type is not None and bar.bar_type == self.hourly_composite_bar_type

    def _is_trend_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite_bar_type is not None and bar.bar_type == self.trend_composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._append_bar(data, record_scan=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_hourly_bar(bar):
            self._append_bar(bar, record_scan=True)
            return

        if self._is_trend_bar(bar):
            self._append_bar(bar, record_scan=False)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar, record_scan=False)
        if len(self._closes_1h) < 3 or len(self._closes_4h) < 2:
            return

        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        thesis = build_thesis(
            list(self._closes_1h),
            list(self._closes_4h),
            list(self._closes_15m),
            list(self._volumes_1h),
            list(self._scan_history),
            hour,
            {
                "token": "ETH",
                "min_score": self.config.min_score,
                "min_reasons": self.config.min_reasons,
                "min_rank_jump": self.config.min_rank_jump,
                "min_prev_rank": self.config.min_prev_rank,
                "min_vol_ratio": self.config.min_vol_ratio,
                "min_cc_15m": self.config.min_cc_15m,
                "min_price_1h_align_pct": self.config.min_price_1h_align_pct,
                "min_velocity_override": self.config.min_velocity_override,
                "min_velocity_floor": self.config.min_velocity_floor,
                "use_top_rank_cutoff": self.config.use_top_rank_cutoff,
                "leverage": self.config.leverage,
                "margin_pct": self.config.margin_pct,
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
        margin_pct = float(thesis.get("margin_pct", self.config.margin_pct))
        self._enter(side, bar.close.as_double(), leverage, margin_pct, bar.ts_event)

    def _append_bar(self, bar: Bar, record_scan: bool) -> None:
        close = bar.close.as_double()
        if self._is_signal_bar(bar):
            self._closes_15m.append(close)
        elif self._is_hourly_bar(bar):
            self._closes_1h.append(close)
            self._volumes_1h.append(bar.volume.as_double())
            if record_scan and len(self._closes_15m) >= 2 and len(self._closes_4h) >= 2:
                snapshot = build_market_snapshot(
                    "ETH",
                    list(self._closes_1h),
                    list(self._closes_4h),
                    list(self._closes_15m),
                )
                if snapshot is not None:
                    self._scan_history.append(snapshot)
        elif self._is_trend_bar(bar):
            self._closes_4h.append(close)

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
        held_minutes = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 60_000_000_000

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        if held_minutes >= float(self.config.hard_timeout_minutes):
            self._close_position("hard_timeout")
            return True

        if self.config.use_dead_weight_cut and held_minutes >= float(self.config.dead_weight_minutes):
            if self._peak_roe_pct < 1.0:
                self._close_position("dead_weight")
                return True

        if (
            self.config.use_weak_peak_cut
            and held_minutes >= float(self.config.weak_peak_minutes)
            and self._peak_roe_pct < float(self.config.weak_peak_min_roe_pct)
        ):
            self._close_position("weak_peak_cut")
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
        self.log.info(f"Closing Roach position: {reason}")
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_entry_state()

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
        leverage: float,
        margin_pct: float,
        ts_event: int,
    ) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, leverage, margin_pct)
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

    def _position_quantity(self, price: float, leverage: float, margin_pct: float):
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
        notional = equity * (margin_pct / 100.0) * leverage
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
            self.hourly_composite_bar_type,
            self.trend_composite_bar_type,
            self.signal_bar_type,
            self.hourly_bar_type,
            self.trend_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._closes_15m.clear()
        self._closes_1h.clear()
        self._closes_4h.clear()
        self._volumes_1h.clear()
        self._scan_history.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

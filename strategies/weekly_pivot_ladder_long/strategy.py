from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class PivotLevels:
    pivot: float
    supports: tuple[float, float, float, float]
    resistances: tuple[float, float, float, float]


@dataclass
class ActiveLeg:
    level: int
    target: float


class WeeklyPivotLadderLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    s1_offset: float = 155.0
    s2_offset: float = 310.0
    s3_offset: float = 465.0
    s4_offset: float = 775.0
    r1_offset: float = 155.0
    r2_offset: float = 310.0
    r3_offset: float = 465.0
    r4_offset: float = 775.0
    leg_notional_fraction: PositiveFloat = 0.25
    warmup_days: PositiveInt = 120


class WeeklyPivotLadderLong(Strategy):
    """Weekly pivot support ladder with resistance take-profits.

    FMZ index 3200 (基于均值回归的多层级支撑阻力周线交易策略-Multi-Level-Support-Resistance-Weekly-Mean-Reversion-Trading-Strategy.md).
    Prior-week HLC via ``1-WEEK-LAST-EXTERNAL`` feeds pivot and S1–S4/R1–R4 offsets.
    Long when daily low touches each support once per week; partial exits at matching
    resistance. Pine point offsets kept as USDT distances (NQ-tuned defaults).
    Chart ``period: 1d`` with ``request.security(..., W, ...)`` → daily signal bars.
    NETTING collapses separate Pine entries into tracked legs with partial closes.

    Changelog:
    - 2026-08-13: Build weekly levels from last completed week HLC when the weekly
      bar rolls, not a stale ``_prev_week_hlc`` snapshot from the prior ISO week key.
    """

    def __init__(self, config: WeeklyPivotLadderLongConfig) -> None:
        super().__init__(config)
        if config.leg_notional_fraction * 4.0 > 1.0:
            raise ValueError("leg_notional_fraction * 4 must be <= 1")
        self.instrument: Instrument | None = None
        self.daily_bar_type = config.bar_type
        self.weekly_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.weekly_bar_spec}",
        )
        self._pending_week_hlc: tuple[float, float, float] | None = None
        self._completed_week_hlc: tuple[float, float, float] | None = None
        self._weekly_bar_week_key = ""
        self._levels: PivotLevels | None = None
        self._week_key = ""
        self._entered_levels: set[int] = set()
        self._active_legs: list[ActiveLeg] = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._stage_weekly_bar(data)
        elif data.bar_type == self.daily_bar_type:
            self._maybe_roll_week(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._stage_weekly_bar(bar)
            return
        if bar.bar_type != self.daily_bar_type:
            return

        self._maybe_roll_week(bar)
        if self._levels is None or self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._check_targets(high, close)
        if self._has_pending():
            return
        self._check_entries(low, close)

    def _stage_weekly_bar(self, bar: Bar) -> None:
        hlc = (
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        week_key = self._iso_week_key(bar.ts_event)
        if (
            self._weekly_bar_week_key
            and week_key != self._weekly_bar_week_key
            and self._pending_week_hlc is not None
        ):
            self._completed_week_hlc = self._pending_week_hlc
        self._weekly_bar_week_key = week_key
        self._pending_week_hlc = hlc

    def _maybe_roll_week(self, bar: Bar) -> None:
        week_key = self._iso_week_key(bar.ts_event)
        if week_key == self._week_key:
            return
        source = self._completed_week_hlc or self._pending_week_hlc
        if source is not None:
            self._levels = self._build_levels(source)
        self._week_key = week_key
        self._entered_levels.clear()

    def _build_levels(self, hlc: tuple[float, float, float]) -> PivotLevels:
        high, low, close = hlc
        pivot = (high + low + close) / 3.0
        supports = (
            pivot - float(self.config.s1_offset),
            pivot - float(self.config.s2_offset),
            pivot - float(self.config.s3_offset),
            pivot - float(self.config.s4_offset),
        )
        resistances = (
            pivot + float(self.config.r1_offset),
            pivot + float(self.config.r2_offset),
            pivot + float(self.config.r3_offset),
            pivot + float(self.config.r4_offset),
        )
        return PivotLevels(pivot=pivot, supports=supports, resistances=resistances)

    def _check_targets(self, high: float, close: float) -> None:
        remaining: list[ActiveLeg] = []
        for leg in self._active_legs:
            if high >= leg.target:
                self._close_leg(close)
            else:
                remaining.append(leg)
        self._active_legs = remaining

    def _check_entries(self, low: float, close: float) -> None:
        assert self._levels is not None
        for idx, (support, target) in enumerate(
            zip(self._levels.supports, self._levels.resistances, strict=True),
            start=1,
        ):
            if idx in self._entered_levels:
                continue
            if low <= support:
                self._entered_levels.add(idx)
                if self._open_leg(close):
                    self._active_legs.append(ActiveLeg(level=idx, target=target))

    def _open_leg(self, price: float) -> bool:
        quantity = self._qty(price, float(self.config.leg_notional_fraction))
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _close_leg(self, price: float) -> None:
        quantity = self._qty(price, float(self.config.leg_notional_fraction))
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _iso_week_key(self, ts_ns: int) -> str:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        year, week, _ = dt.isocalendar()
        return f"{year}-W{week:02d}"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, fraction: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._pending_week_hlc = None
        self._completed_week_hlc = None
        self._weekly_bar_week_key = ""
        self._levels = None
        self._week_key = ""
        self._entered_levels.clear()
        self._active_legs.clear()

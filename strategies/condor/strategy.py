from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)

from strategies.condor.scoring import build_thesis
from strategies.condor.scoring import trend_structure


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Condor wide DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 100.0:
        return 94.0
    if peak_roe_pct >= 60.0:
        return 90.0
    if peak_roe_pct >= 40.0:
        return 85.0
    if peak_roe_pct >= 25.0:
        return 70.0
    if peak_roe_pct >= 15.0:
        return 50.0
    if peak_roe_pct >= 8.0:
        return 30.0
    return None


class CondorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Trend-continuation apex sniper ported from Senpi Condor."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    hourly_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 10.0
    min_4h_magnitude: PositiveFloat = 0.8
    min_1h_magnitude: PositiveFloat = 0.3
    min_15m_velocity: PositiveFloat = 0.1
    macro_gate_threshold_pct: PositiveFloat = 10.0
    strongly_tilted_pct: PositiveFloat = 0.8
    margin_pct: PositiveFloat = 50.0
    leverage: PositiveFloat = 5.0
    max_leverage: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.50
    max_total_exposure_fraction: PositiveFloat = 0.80
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_roe_pct: PositiveFloat = 20.0
    max_hold_hours: PositiveInt = 24
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_hours: PositiveInt = 2
    max_entries_per_day: PositiveInt = 1
    allow_short: bool = False
    warmup_days: PositiveInt = 10


class Condor(Strategy):
    """Single-asset trend-continuation apex sniper ported from Senpi Condor.

    Enters when 4-hour, 1-hour, and 15-minute momentum align and 4-hour plus
    daily structure confirm direction (replacing Senpi's smart-money consensus).
    Exits use Condor's wide DSL-style trailing ladder with a 20% catastrophic
    stop and a 24-hour hard timeout. At most one entry per day.
    """

    def __init__(self, config: CondorConfig) -> None:
        super().__init__(config)
        if config.margin_pct > 80.0:
            raise ValueError("Condor dynamic sizing exceeds the measured envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.hourly_bar_type, self.hourly_composite_bar_type = self._resolve_bar_type(config.hourly_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 20
        self._closes_15m: deque[float] = deque(maxlen=history)
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._trend_lows: deque[float] = deque(maxlen=history)
        self._trend_highs: deque[float] = deque(maxlen=history)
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
        self._blocked_thesis: tuple[str, float, float] | None = None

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

        if self._exit_pending:
            self._append_bar(bar)
            self._finish_exit()
            return

        if self._is_hourly_bar(bar) or self._is_trend_bar(bar) or self._is_daily_bar(bar):
            self._append_bar(bar)
            if self._is_trend_bar(bar):
                self._maybe_exit_on_trend(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        if len(self._closes_4h) < 2 or len(self._closes_1h) < 2:
            return

        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        thesis = build_thesis(
            list(self._closes_15m),
            list(self._closes_1h),
            list(self._closes_4h),
            list(self._trend_lows),
            list(self._trend_highs),
            list(self._daily_lows),
            list(self._daily_highs),
            hour,
            {
                "trend_lookback": self.config.trend_lookback,
                "min_score": self.config.min_score,
                "min_4h_magnitude": self.config.min_4h_magnitude,
                "min_1h_magnitude": self.config.min_1h_magnitude,
                "min_15m_velocity": self.config.min_15m_velocity,
                "macro_gate_threshold_pct": self.config.macro_gate_threshold_pct,
                "strongly_tilted_pct": self.config.strongly_tilted_pct,
            },
        )
        if thesis is None:
            self._blocked_thesis = None

        if not self.portfolio.is_flat(self.config.instrument_id):
            if self._manage_open_position(bar, thesis):
                return
            return

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        # 未成交开仓被取消后，先清理仅在提交时写入的信号状态。
        if self._entry_side is not None:
            self._clear_entry_state()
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
        leverage = min(
            float(thesis.get("leverage", self.config.leverage)),
            float(self.config.max_leverage),
            float(self.config.leverage),
        )
        margin_pct = float(thesis.get("margin_pct", self.config.margin_pct))
        signature = (direction, leverage, margin_pct)
        if signature == self._blocked_thesis:
            return
        if not self._enter(side, bar.close.as_double(), leverage, margin_pct, bar.ts_event):
            # 评分和风控输入不变时，不自动重试确定性的 sizing 拒绝。
            self._blocked_thesis = signature
        else:
            self._blocked_thesis = None

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_15m.append(close)
        elif self._is_hourly_bar(bar):
            self._closes_1h.append(close)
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
        held_hours = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 3_600_000_000_000

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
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
        self.log.info(f"Closing Condor position: {reason}")
        self._exit_pending = True
        self._finish_exit()

    def _finish_exit(self) -> None:
        """保护退出持续到真实空仓；拒单或撤单后在下一根重新提交。"""
        pending = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        orders = list({id(order): order for order in (*pending, *inflight)}.values())
        for order in orders:
            if not order.is_reduce_only and not order.is_pending_cancel:
                self.cancel_order(order)
        if not self.portfolio.is_flat(self.config.instrument_id):
            if not orders:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if orders:
            return
        self._clear_entry_state()
        self._exit_pending = False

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
    ) -> bool:
        assert self.instrument is not None
        quantity = self._position_quantity(price, leverage, margin_pct)
        if quantity is None:
            return False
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
        return True

    def _position_quantity(self, price: float, leverage: float, margin_pct: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            # 评分档位只作为有界乘数；公共杠杆与实测包络由共享门禁约束。
            multiplier = (margin_pct / float(self.config.margin_pct)) * (leverage / float(self.config.leverage))
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                strategy_size_multiplier=multiplier,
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
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="condor", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="condor", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(),
                     "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure,
                     "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (
            self.composite_bar_type,
            self.hourly_composite_bar_type,
            self.trend_composite_bar_type,
            self.daily_composite_bar_type,
            self.signal_bar_type,
            self.hourly_bar_type,
            self.trend_bar_type,
            self.daily_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._closes_15m.clear()
        self._closes_1h.clear()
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
        self._exit_pending = False
        self._blocked_thesis = None

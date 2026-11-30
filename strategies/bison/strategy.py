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

from strategies.bison.scoring import build_thesis
from strategies.bison.scoring import margin_tier_pct
from strategies.bison.scoring import trend_structure


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    if peak_roe_pct >= 100.0:
        return 85.0
    if peak_roe_pct >= 75.0:
        return 75.0
    if peak_roe_pct >= 50.0:
        return 60.0
    if peak_roe_pct >= 30.0:
        return 40.0
    if peak_roe_pct >= 20.0:
        return 25.0
    if peak_roe_pct >= 10.0:
        return 0.0
    return None


class BisonConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Conviction momentum holder ported from Senpi Bison."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trend_lookback: PositiveInt = 6
    min_score: PositiveFloat = 11.0
    min_vol_trend_pct: PositiveFloat = 10.0
    rsi_max_long: PositiveFloat = 72.0
    rsi_min_short: PositiveFloat = 28.0
    leverage: PositiveFloat = 10.0
    min_leverage: PositiveFloat = 7.0
    max_leverage: PositiveFloat = 10.0
    stop_loss_roe_pct: PositiveFloat = 30.0
    weak_peak_minutes: PositiveInt = 60
    weak_peak_min_roe_pct: PositiveFloat = 3.0
    use_weak_peak_cut: bool = True
    recent_signal_ttl_hours: PositiveInt = 1
    cooldown_hours: PositiveInt = 2
    max_entries_per_day: PositiveInt = 3
    allow_short: bool = True
    warmup_days: PositiveInt = 15
    max_total_exposure_fraction: PositiveFloat = 0.375


class Bison(Strategy):
    """Single-asset conviction momentum holder ported from Senpi Bison.

    Enters when a 9-factor composite (4h/1h trend, momentum, volume, RSI) clears
    a high conviction floor. Daily trend alignment replaces Senpi's smart-money
    gate. Exits use Bison's wide DSL-style trailing ladder with a 30% catastrophic
    stop and optional weak-peak cut; no time-based cuts.
    """

    def __init__(self, config: BisonConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_bar_type(config.daily_bar_spec)
        history = config.trend_lookback + 20
        self._closes_1h: deque[float] = deque(maxlen=history)
        self._highs_1h: deque[float] = deque(maxlen=history)
        self._lows_1h: deque[float] = deque(maxlen=history)
        self._volumes_1h: deque[float] = deque(maxlen=history)
        self._closes_4h: deque[float] = deque(maxlen=history)
        self._highs_4h: deque[float] = deque(maxlen=history)
        self._lows_4h: deque[float] = deque(maxlen=history)
        self._highs_1d: deque[float] = deque(maxlen=history)
        self._lows_1d: deque[float] = deque(maxlen=history)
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

        if self.trend_composite_bar_type is None:
            self.request_bars(self.trend_bar_type, start=start)
            self.subscribe_bars(self.trend_bar_type)
        elif self.trend_composite_bar_type not in aggregated_types:
            aggregated_types.append(self.trend_composite_bar_type)
            self.subscribe_bars(self.trend_composite_bar_type)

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
            if self._is_trend_bar(bar):
                self._maybe_exit_on_trend(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        if len(self._closes_4h) < 4:
            return

        thesis = build_thesis(
            list(self._closes_1h),
            list(self._highs_1h),
            list(self._lows_1h),
            list(self._volumes_1h),
            list(self._closes_4h),
            list(self._highs_4h),
            list(self._lows_4h),
            list(self._highs_1d),
            list(self._lows_1d),
            {
                "trend_lookback": self.config.trend_lookback,
                "min_score": self.config.min_score,
                "min_vol_trend_pct": self.config.min_vol_trend_pct,
                "rsi_max_long": self.config.rsi_max_long,
                "rsi_min_short": self.config.rsi_min_short,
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
        base_margin_pct = float(self.config.order_fraction) * 100.0
        tier_margin = margin_tier_pct(thesis["score"], base_margin_pct)
        tier_multiplier = tier_margin / base_margin_pct
        leverage = min(float(self.config.leverage), float(self.config.max_leverage))
        leverage = max(leverage, float(self.config.min_leverage))
        self._enter(side, bar.close.as_double(), tier_multiplier, leverage, bar.ts_event)

    def _append_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._is_signal_bar(bar):
            self._closes_1h.append(close)
            self._lows_1h.append(low)
            self._highs_1h.append(high)
            self._volumes_1h.append(bar.volume.as_double())
        elif self._is_trend_bar(bar):
            self._closes_4h.append(close)
            self._lows_4h.append(low)
            self._highs_4h.append(high)
        elif self._is_daily_bar(bar):
            self._highs_1d.append(high)
            self._lows_1d.append(low)

    def _maybe_exit_on_trend(self, bar: Bar) -> None:
        if len(self._lows_4h) < self.config.trend_lookback:
            return
        trend_4h, _ = trend_structure(
            list(self._lows_4h),
            list(self._highs_4h),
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
        ttl_ns = int(self.config.recent_signal_ttl_hours) * 3_600 * 1_000_000_000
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

        if roe_pct <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        if self.config.use_weak_peak_cut and self._entry_ns is not None:
            elapsed_min = (bar.ts_event - self._entry_ns) / (60 * 1_000_000_000)
            if elapsed_min >= self.config.weak_peak_minutes and self._peak_roe_pct < float(
                self.config.weak_peak_min_roe_pct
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
        self.log.info(f"Closing Bison position: {reason}")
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
        tier_multiplier: float,
        leverage: float,
        ts_event: int,
    ) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, tier_multiplier, leverage)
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

    def _position_quantity(self, price: float, tier_multiplier: float, leverage: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=leverage,
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=tier_multiplier,
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bison",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bison",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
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
        self._highs_1h.clear()
        self._lows_1h.clear()
        self._volumes_1h.clear()
        self._closes_4h.clear()
        self._highs_4h.clear()
        self._lows_4h.clear()
        self._highs_1d.clear()
        self._lows_1d.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

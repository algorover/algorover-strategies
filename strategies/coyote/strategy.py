from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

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


class CoyoteConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Macro regime classifier adapted from Senpi's Coyote single-asset bet."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    trend_lookback_bars: PositiveInt = 42
    vol_lookback_bars: PositiveInt = 42
    trend_up_threshold_pct: PositiveFloat = 5.0
    trend_down_threshold_pct: PositiveFloat = 5.0
    max_vol_for_trend_pct: PositiveFloat = 80.0
    min_vol_for_crash_pct: PositiveFloat = 60.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.75
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.81
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    cooldown_hours: PositiveInt = 6
    max_entries_per_day: PositiveInt = 2
    max_hold_bars: PositiveInt = 180


def _pct_move(closes: list[float], lookback: int) -> float | None:
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def _realized_vol_pct(closes: list[float], lookback: int, bars_per_year: int = 2190) -> float | None:
    if not closes or len(closes) < lookback + 1:
        return None
    series = closes[-(lookback + 1) :]
    log_returns: list[float] = []
    for prev, curr in zip(series[:-1], series[1:], strict=False):
        if prev <= 0 or curr <= 0:
            continue
        log_returns.append(math.log(curr / prev))
    if len(log_returns) < 2:
        return None
    mean = sum(log_returns) / len(log_returns)
    var = sum((r - mean) ** 2 for r in log_returns) / (len(log_returns) - 1)
    return math.sqrt(var) * math.sqrt(bars_per_year) * 100.0


def _classify_regime(
    move_pct: float | None,
    vol_pct: float | None,
    trend_up_threshold: float,
    trend_down_threshold: float,
    max_vol_for_trend: float,
    min_vol_for_crash: float,
) -> str:
    if move_pct is None or vol_pct is None:
        return "UNKNOWN"
    if move_pct >= trend_up_threshold and vol_pct <= max_vol_for_trend:
        return "TREND_UP"
    if move_pct <= -trend_down_threshold and vol_pct >= min_vol_for_crash:
        return "TREND_DOWN"
    return "CHOP"


def _regime_to_direction(regime: str) -> str | None:
    if regime == "TREND_UP":
        return "LONG"
    if regime == "TREND_DOWN":
        return "SHORT"
    return None


class Coyote(Strategy):
    """Regime classifier ported from Senpi's Coyote strategy.

    Classifies the market from 7-day trend strength and annualized realized
    volatility on 4-hour bars into TREND_UP, TREND_DOWN, or CHOP. Enters long
    in calm uptrends, short in high-volatility crashes, and stays flat in chop.
    Positions exit when the regime no longer supports the current side.
    """

    def __init__(self, config: CoyoteConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        history_len = max(config.trend_lookback_bars, config.vol_lookback_bars) + 2
        self._closes: deque[float] = deque(maxlen=history_len)
        self._last_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None
        self._held_bars = 0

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
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or not self._is_signal_bar(bar):
            return

        self._closes.append(bar.close.as_double())
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
        else:
            self._held_bars += 1
            if self._held_bars >= self.config.max_hold_bars:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        min_bars = max(self.config.trend_lookback_bars, self.config.vol_lookback_bars) + 1
        if len(self._closes) < min_bars:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        closes = list(self._closes)
        move_pct = _pct_move(closes, self.config.trend_lookback_bars)
        vol_pct = _realized_vol_pct(closes, self.config.vol_lookback_bars)
        regime = _classify_regime(
            move_pct,
            vol_pct,
            self.config.trend_up_threshold_pct,
            self.config.trend_down_threshold_pct,
            self.config.max_vol_for_trend_pct,
            self.config.min_vol_for_crash_pct,
        )
        direction = _regime_to_direction(regime)

        if self.portfolio.is_net_long(self.config.instrument_id):
            if direction != "LONG":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if direction != "SHORT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if direction is None:
            return
        if direction == "SHORT" and not self.config.allow_short:
            return
        if not self._can_enter(bar):
            return

        close = bar.close.as_double()
        if direction == "LONG":
            self._enter(OrderSide.BUY, close, bar.ts_event)
        else:
            self._enter(OrderSide.SELL, close, bar.ts_event)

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

    def _enter(self, side: OrderSide, price: float, ts_event: int) -> None:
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
                strategy_slug="coyote", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="coyote", instrument_id=str(self.config.instrument_id),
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
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._held_bars = 0

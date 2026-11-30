from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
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

_NY = ZoneInfo("America/New_York")


class BoxBreakoutSilverBulletSessionConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    session_start_minutes: PositiveInt = 600
    session_end_minutes: PositiveInt = 960
    take_profit_multiple: PositiveFloat = 2.0
    warmup_days: PositiveInt = 14


class BoxBreakoutSilverBulletSession(Strategy):
    """NY-session FVG box breakout with limit entry and 2R bracket.

    FMZ index 3580 (Box-Breakout-Based-Silver-Bullet-Strategy.md). Executable Pine detects
    ``high[2] < low`` / ``low[2] > high`` FVG gaps during America/New_York 10:00–16:00,
    one signal per day, limit entry at gap edge, stop at bar[2] extreme, TP at 2× gap width.
    Flatten at hour >= 16 NY. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL`` (Binance
    supports 3m). Pine session ``1000-1600:23456`` is Monday–Friday America/New_York.
    Limit fills when bar low/high touches the entry level on the signal or later bars.

    Changelog:
    - 2026-08-17: restore 3-minute bars (was wrongly remapped to 1-hour as if 3m were
      unsupported); apply NY weekday filter from Pine ``:23456``.
    """

    def __init__(self, config: BoxBreakoutSilverBulletSessionConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[tuple[float, float, float]] = deque(maxlen=3)
        self._fvg_drawn_day: int | None = None
        self._pending_side: OrderSide | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._ingest(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        ny = self._ny_parts(bar)
        if ny is None:
            self._ingest(bar)
            return

        day_key, hour, minute, weekday = ny
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._manage_brackets(bar, long=is_long)
            if hour >= 16:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trade_state()
                self._ingest(bar)
                return

        if self._pending_side is not None and not is_long and not is_short:
            self._try_limit_fill(bar)

        if hour >= 16:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trade_state()
            self._ingest(bar)
            return

        if len(self._bars) >= 2:
            high_2, low_2, _ = self._bars[-2]
            low = bar.low.as_double()
            high = bar.high.as_double()
            in_session = self._in_session(hour, minute, weekday)
            if (
                in_session
                and hour <= 16
                and self._fvg_drawn_day != day_key
                and not is_long
                and not is_short
                and self._pending_side is None
            ):
                mult = float(self.config.take_profit_multiple)
                if high_2 < low:
                    entry = low
                    stop = low_2
                    gap = abs(low_2 - entry)
                    self._pending_side = OrderSide.BUY
                    self._entry_price = entry
                    self._stop_price = stop
                    self._take_profit_price = entry + gap * mult
                    self._fvg_drawn_day = day_key
                    self._try_limit_fill(bar)
                elif low_2 > high:
                    entry = high
                    stop = high_2
                    gap = abs(high_2 - entry)
                    self._pending_side = OrderSide.SELL
                    self._entry_price = entry
                    self._stop_price = stop
                    self._take_profit_price = entry - gap * mult
                    self._fvg_drawn_day = day_key
                    self._try_limit_fill(bar)

        self._ingest(bar)

    def _manage_brackets(self, bar: Bar, *, long: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return
        if long and (low <= self._stop_price or high >= self._take_profit_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trade_state()
        elif not long and (high >= self._stop_price or low <= self._take_profit_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trade_state()

    def _try_limit_fill(self, bar: Bar) -> None:
        if self._pending_side is None or self._has_pending():
            return
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._pending_side == OrderSide.BUY and low <= self._entry_price:
            self._enter(OrderSide.BUY, self._entry_price)
            self._pending_side = None
        elif self._pending_side == OrderSide.SELL and high >= self._entry_price:
            self._enter(OrderSide.SELL, self._entry_price)
            self._pending_side = None

    def _in_session(self, hour: int, minute: int, weekday: int) -> bool:
        if weekday >= 5:
            return False
        now = hour * 60 + minute
        start = int(self.config.session_start_minutes)
        end = int(self.config.session_end_minutes)
        return start <= now < end

    def _ny_parts(self, bar: Bar) -> tuple[int, int, int, int] | None:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).astimezone(_NY)
        return (
            ts.year * 10000 + ts.month * 100 + ts.day,
            ts.hour,
            ts.minute,
            ts.weekday(),
        )

    def _ingest(self, bar: Bar) -> None:
        self._bars.append(
            (bar.high.as_double(), bar.low.as_double(), bar.close.as_double()),
        )

    def _clear_trade_state(self) -> None:
        self._pending_side = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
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
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="box-breakout-silver-bullet-session",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="box-breakout-silver-bullet-session",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._fvg_drawn_day = None
        self._clear_trade_state()

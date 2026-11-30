from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "session-donchian-cloud-scalp"


class SessionDonchianCloudScalpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_window: PositiveInt = 13
    slow_window: PositiveInt = 52
    instant_period: PositiveInt = 3
    cloud_min_percent: PositiveFloat = 1.0
    session_start: str = "10:00"
    session_end: str = "15:00"
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SessionDonchianCloudScalp(Strategy):
    """Session-gated dual Donchian cloud breakout scalper.

    FMZ index 3039 (Session-Breakout-Scalping-Strategy.md). Daily slow mid-range
    plus fast Donchian clipped inside; ``cloud_percent = (fast_mid - slow_mid)/ATR``.
    Long when session open, EMA instant price above fast mid, cloud bullish; short
    symmetric. Stop entries at slow high/low approximated via bar touch; protective
    stops at fast/slow bounds; session close or cloud flip closes. Source
    ``period: 1h`` (no ``request.security``) → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing Pine
    default sizing). A same-bar exit followed by an entry closes reduce-only first and
    defers the entry until ``on_position_closed`` proves the account flat with no pending
    orders. A protective-stop hit cancels open orders and latches reduce-only closes until
    flat with nothing pending. After a restart without stop state the position is closed
    through the same latch (the Donchian stop level cannot be recovered).
    """

    def __init__(self, config: SessionDonchianCloudScalpConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        fw = int(config.fast_window)
        sw = int(config.slow_window)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_lows: deque[float] = deque(maxlen=fw)
        self._fast_highs: deque[float] = deque(maxlen=fw)
        self._tr_values: deque[float] = deque(maxlen=sw)
        self._slow_high_day: float | None = None
        self._slow_low_day: float | None = None
        self._prev_day: datetime | None = None
        self._was_in_session = False
        self._sess_start_min = self._parse_hhmm(config.session_start)
        self._sess_end_min = self._parse_hhmm(config.session_end)
        self._instant_ema: float | None = None
        self._atr_rma: float | None = None
        self._prev_close: float | None = None
        self._cloud_percent = 0.0
        self._fast_mid = 0.0
        self._slow_mid = 0.0
        self._slow_high = 0.0
        self._slow_low = 0.0
        self._exit_long_stop = 0.0
        self._exit_short_stop = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    @staticmethod
    def _parse_hhmm(value: str) -> int:
        hour, minute = value.split(":")
        return int(hour) * 60 + int(minute)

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        in_session = self._in_session(bar_time)
        sess_close_bar = self._was_in_session and not in_session
        sess_open = in_session
        self._was_in_session = in_session

        self._advance(bar)
        if self._atr_rma is None or self._slow_high_day is None or self._slow_low_day is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        cloud = self._cloud_percent
        cloud_min = float(self.config.cloud_min_percent)
        instant = self._instant_ema if self._instant_ema is not None else close

        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long and self._exit_long_stop <= 0.0) or (is_short and self._exit_short_stop <= 0.0):
            # Restart without stop state: the Donchian stop cannot be rebuilt, so close.
            self._latch_exit(True)
            return

        buy_close = sess_close_bar or cloud < 0.0
        sell_close = sess_close_bar or cloud > 0.0

        closed = False
        if is_long:
            if low <= self._exit_long_stop:
                self._latch_exit(True)
                return
            if buy_close:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._exit_long_stop = 0.0
                is_long = False
                closed = True
        if is_short:
            if high >= self._exit_short_stop:
                self._latch_exit(True)
                return
            if sell_close:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._exit_short_stop = 0.0
                is_short = False
                closed = True

        buy_entry = sess_open and instant > self._fast_mid and cloud > cloud_min
        sell_entry = sess_open and instant < self._fast_mid and cloud < -cloud_min

        if buy_entry and not is_long and high >= self._slow_high:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                closed = True
            self._open(OrderSide.BUY, close, max(self._slow_low, self._fast_low), defer=closed)
        elif sell_entry and not is_short and low <= self._slow_low:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                closed = True
            self._open(OrderSide.SELL, close, min(self._slow_high, self._fast_high), defer=closed)

    def _open(self, side: OrderSide, price: float, stop: float, *, defer: bool) -> None:
        if defer:
            # A close was submitted on this bar: open only once actually flat.
            self._deferred_entry = (side, price, stop)
            return
        self._enter(side, price)
        if side == OrderSide.BUY:
            self._exit_long_stop = stop
        else:
            self._exit_short_stop = stop

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop, defer=False)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._exit_long_stop = 0.0
        self._exit_short_stop = 0.0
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

    def _in_session(self, bar_time: datetime) -> bool:
        minute = bar_time.hour * 60 + bar_time.minute
        start = self._sess_start_min
        end = self._sess_end_min
        if start < end:
            return start <= minute < end
        return minute >= start or minute < end

    def _advance(self, bar: Bar) -> None:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        bar_day = bar_time.date()
        high = bar.high.as_double()
        low = bar.low.as_double()
        day_open = self._prev_day is None or bar_day != self._prev_day
        if day_open:
            self._prev_day = bar_day
            self._slow_high_day = high
            self._slow_low_day = low
        else:
            assert self._slow_high_day is not None and self._slow_low_day is not None
            self._slow_high_day = max(self._slow_high_day, high)
            self._slow_low_day = min(self._slow_low_day, low)

        self._slow_high = self._slow_high_day
        self._slow_low = self._slow_low_day
        close = bar.close.as_double()
        prev_close = self._prev_close if self._prev_close is not None else close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        self._tr_values.append(tr)
        self._atr_rma = rma_next(self._atr_rma, tr, int(self.config.slow_window))

        self._fast_lows.append(low)
        self._fast_highs.append(high)
        fast_low = max(self._slow_low, min(self._fast_lows)) if self._fast_lows else low
        fast_high = min(self._slow_high, max(self._fast_highs)) if self._fast_highs else high
        self._fast_low = fast_low
        self._fast_high = fast_high
        self._fast_mid = (fast_low + fast_high) / 2.0
        self._slow_mid = (self._slow_high + self._slow_low) / 2.0
        if self._atr_rma and self._atr_rma > 0:
            self._cloud_percent = (self._fast_mid - self._slow_mid) / self._atr_rma
        self._instant_ema = ema_next(self._instant_ema, close, int(self.config.instant_period))
        self._prev_close = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_lows.clear()
        self._fast_highs.clear()
        self._tr_values.clear()
        self._slow_high_day = None
        self._slow_low_day = None
        self._prev_day = None
        self._was_in_session = False
        self._instant_ema = None
        self._atr_rma = None
        self._prev_close = None
        self._exit_long_stop = 0.0
        self._exit_short_stop = 0.0
        self._exit_pending = False
        self._deferred_entry = None

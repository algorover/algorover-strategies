from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def long_condition(
    *,
    close: float,
    ema: float,
    prev_distance: float | None,
    macd: float,
    max_distance: float,
) -> bool:
    """Return whether the Pine long gate is satisfied on this bar."""
    distance = close - ema
    if distance > max_distance:
        return False
    if prev_distance is None:
        return False
    if distance < prev_distance:
        return False
    return macd <= 0.0


def monthly_add_due(
    *,
    has_position: bool,
    long_active: bool,
    bar_month: int,
    bar_year: int,
    last_month: int | None,
    last_year: int | None,
) -> bool:
    """Mirror Pine monthly pyramid when still long and the calendar advances."""
    if not has_position or not long_active or last_month is None or last_year is None:
        return False
    return bar_year > last_year or (bar_year == last_year and bar_month > last_month)


class GoldenEmaMacdMonthlyDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    max_ema_distance: PositiveFloat = 50000.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 250


class GoldenEmaMacdMonthlyDcaLong(Strategy):
    """EMA distance and non-positive MACD long DCA with monthly pyramiding.

    FMZ index 4378 (定投Golden趋势追踪策略Golden-Trend-Tracking-Strategy-Based-on-Periodic-Investment.md).
    Executable Pine: enter long when ``distFromMean <= maxEmaDistance``, distance is
  non-decreasing, and ``macd <= 0``; add once per new month/year while still long.
    Pine ``if true strategy.close_all()`` flattens every bar and is omitted; framework
    ``on_stop`` handles end-of-run cleanup. Unused start/end date inputs and ``inDateRange=true``
    are not enforced. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-19: require prior-bar distance (Pine ``distFromMean[1]`` na → false).
    """

    def __init__(self, config: GoldenEmaMacdMonthlyDcaLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._prev_distance: float | None = None
        self._long_active = False
        self._last_entry_month: int | None = None
        self._last_entry_year: int | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return
        open_initial, add_monthly = state
        if not open_initial and not add_monthly:
            return
        close = bar.close.as_double()
        self._enter(close)
        bar_dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        self._last_entry_month = bar_dt.month
        self._last_entry_year = bar_dt.year
        self._long_active = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._ema.initialized or not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        ema_val = float(self._ema.value)
        macd_val = float(self._macd_fast.value) - float(self._macd_slow.value)
        active = long_condition(
            close=close,
            ema=ema_val,
            prev_distance=self._prev_distance,
            macd=macd_val,
            max_distance=float(self.config.max_ema_distance),
        )
        self._prev_distance = close - ema_val
        if not trade:
            if active:
                self._long_active = True
            return None
        has_position = self.portfolio.is_net_long(self.config.instrument_id)
        if active:
            self._long_active = True
        bar_dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        open_initial = active and not has_position
        add_monthly = active and monthly_add_due(
            has_position=has_position,
            long_active=self._long_active,
            bar_month=bar_dt.month,
            bar_year=bar_dt.year,
            last_month=self._last_entry_month,
            last_year=self._last_entry_year,
        )
        return open_initial, add_monthly

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._prev_distance = None
        self._long_active = False
        self._last_entry_month = None
        self._last_entry_year = None

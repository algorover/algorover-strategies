from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class DailyEmaCrossDcaCloseLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_investment_usd: PositiveFloat = 50000.0
    ema_periods: tuple[int, ...] = (5, 10, 20, 50, 100, 200)
    trade_count_limit: PositiveInt = 10000
    enable_sell: bool = True
    warmup_days: PositiveInt = 230


class DailyEmaCrossDcaCloseLong(Strategy):
    """Daily fixed-notional DCA on EMA cross with bar-close flatten.

    FMZ index 4793 (每日均成本策略结合EMA触碰信号Daily-DCA-Strategy-with-Touching-EMAs.md).
    On each new day after start, buy ``daily_investment / close`` when close
    crosses above any configured EMA and trade count is below the limit; when
    ``enable_sell`` is true the Pine script calls ``strategy.close_all`` every
    bar (``sell_condition = true``). Narrative SMA stop is not in executable
    Pine. Source ``period: 3m`` calendar logic → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: review — ``isNewDay`` uses full calendar date, not
    ``dayofmonth`` alone.
    """

    def __init__(self, config: DailyEmaCrossDcaCloseLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._emas = [ExponentialMovingAverage(period) for period in config.ema_periods]
        self._prev_close: float | None = None
        self._prev_date: date | None = None
        self._trade_count = 0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        for ema in self._emas:
            ema.update_raw(close)

        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        bar_date = ts.date()

        if not trade:
            self._prev_close = close
            self._prev_date = bar_date
            return

        if not all(ema.initialized for ema in self._emas):
            self._prev_close = close
            self._prev_date = bar_date
            return

        is_new_day = self._prev_date is not None and bar_date != self._prev_date
        ema_cross = False
        if self._prev_close is not None:
            for ema in self._emas:
                ema_val = float(ema.value)
                if crossed_over(self._prev_close, ema_val, close, ema_val):
                    ema_cross = True
                    break

        if (
            not self._has_pending()
            and is_new_day
            and ema_cross
            and self._trade_count < int(self.config.trade_count_limit)
            and close > 0.0
        ):
            if self._submit_buy(close):
                self._trade_count += 1

        if self.config.enable_sell and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._prev_close = close
        self._prev_date = bar_date

    def _submit_buy(self, price: float) -> bool:
        assert self.instrument is not None
        raw = float(self.config.daily_investment_usd) / (price * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in self._emas:
            ema.reset()
        self._prev_close = None
        self._prev_date = None
        self._trade_count = 0

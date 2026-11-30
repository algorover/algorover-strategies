from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class MonthlyEmacdCrossDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 50
    ema_slow: PositiveInt = 200
    emacd_signal: PositiveInt = 20
    bars_per_entry: PositiveInt = 240
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class MonthlyEmacdCrossDcaLong(Strategy):
    """Monthly EMACD bullish-cross DCA long with calendar month-end exit.

    FMZ index 4753. Pine allows one entry per 240 hourly bars when
    ``ta.crossover(emacd, emacd_signal)`` where ``emacd = ema50 - ema200``.
    Executable Pine uses ``strategy.close_all`` on ``barstate.islast``; this port
    closes at each UTC month boundary to match the monthly DCA narrative.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction``
    replaces commented Pine cash sizing.

    Changelog 2026-08-20: review — allow pyramiding DCA entries while long.
    """

    def __init__(self, config: MonthlyEmacdCrossDcaLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._emacd_signal: float | None = None
        self._prev_emacd: float | None = None
        self._prev_signal: float | None = None
        self._bar_count = 0
        self._entry_number = 0
        self._current_month: tuple[int, int] | None = None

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
        entry_sig, month_exit = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if month_exit and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if self._has_pending():
            return
        if entry_sig:
            self._entry_number += 1
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _month_key(self, ts_event: int) -> tuple[int, int]:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.year, dt.month

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        month_key = self._month_key(bar.ts_event)
        month_exit = False
        if trade and self._current_month is not None and month_key != self._current_month:
            month_exit = True
        self._current_month = month_key

        self._ema_fast = ema_next(self._ema_fast, close, int(self.config.ema_fast))
        self._ema_slow = ema_next(self._ema_slow, close, int(self.config.ema_slow))
        if self._ema_fast is None or self._ema_slow is None:
            return False, month_exit

        emacd = self._ema_fast - self._ema_slow
        self._emacd_signal = ema_next(self._emacd_signal, emacd, int(self.config.emacd_signal))
        if self._emacd_signal is None:
            return False, month_exit

        prev_emacd = self._prev_emacd
        prev_signal = self._prev_signal
        self._prev_emacd = emacd
        self._prev_signal = self._emacd_signal

        if not trade or prev_emacd is None or prev_signal is None:
            return False, month_exit

        self._bar_count += 1
        interval_ready = self._bar_count > self._entry_number * int(self.config.bars_per_entry)
        cross_up = crossed_over(prev_emacd, prev_signal, emacd, self._emacd_signal)
        return interval_ready and cross_up, month_exit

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
        self._ema_fast = None
        self._ema_slow = None
        self._emacd_signal = None
        self._prev_emacd = None
        self._prev_signal = None
        self._bar_count = 0
        self._entry_number = 0
        self._current_month = None

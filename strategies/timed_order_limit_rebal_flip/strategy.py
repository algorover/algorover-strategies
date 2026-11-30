from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import NonNegativeInt
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def is_execution_time(ts_event_ns: int, hour: int, minute: int) -> bool:
    """Return whether the bar timestamp matches the Pine ``inDateRange`` instant."""
    dt = datetime.fromtimestamp(ts_event_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour == hour and dt.minute == minute


class TimedOrderLimitRebalFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    execution_hour: PositiveInt = 1
    execution_minute: NonNegativeInt = 0
    limit_discount_pct: PositiveFloat = 1.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 7


class TimedOrderLimitRebalFlip(Strategy):
    """Timed short entry plus 1% below close limit buy rebalance.

    FMZ index 4384 (定时下单策略Timed-Order-Strategy.md). Executable Pine at the
    configured UTC hour/minute: ``strategy.entry("Sell", strategy.short)`` then
    ``strategy.entry("Buy", strategy.long, limit=close*0.99)``. Source
    ``period: 1h`` →     ``1-HOUR-LAST-EXTERNAL``. Date-range inputs are omitted;
    the backtest window defines the active span.
    Review 2026-08-19: cancel stale GTC limits before the pending guard so
    each scheduled rebalance is not blocked by the prior day's limit order.
    """

    def __init__(self, config: TimedOrderLimitRebalFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        if config.execution_hour > 23:
            raise ValueError("execution_hour must be <= 23")
        if config.execution_minute > 59:
            raise ValueError("execution_minute must be <= 59")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._last_execution_day: int | None = None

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

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if not is_execution_time(
            bar.ts_event,
            int(self.config.execution_hour),
            int(self.config.execution_minute),
        ):
            return

        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = dt.year * 10000 + dt.month * 100 + dt.day
        if self._last_execution_day == day_key:
            return
        self._last_execution_day = day_key

        close = bar.close.as_double()
        if close <= 0.0:
            return

        self.cancel_all_orders(self.config.instrument_id)
        if self._has_pending():
            return

        qty = self._qty_from_fraction(close)
        if qty is None:
            return

        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )

        limit_price = close * (1.0 - float(self.config.limit_discount_pct) / 100.0)
        if limit_price <= 0.0:
            return
        try:
            limit_qty = self.instrument.make_qty(
                qty.as_double(),
                round_down=True,
            )
        except ValueError:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=limit_qty,
                price=self.instrument.make_price(limit_price),
                time_in_force=TimeInForce.GTC,
            ),
        )

    def _qty_from_fraction(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        notional = balance.as_double() * float(self.config.notional_fraction)
        raw = notional / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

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
        self._last_execution_day = None

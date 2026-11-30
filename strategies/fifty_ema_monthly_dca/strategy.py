from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


MONTH_NS = 30 * 24 * 60 * 60 * 1_000_000_000


def bar_action(
    *,
    close: float,
    ema: float,
    has_position: bool,
    dca_due: bool,
) -> tuple[bool, bool, bool]:
    """Return ``(initial entry, DCA addition, full exit)`` action flags.

    The FMZ source uses strict greater-than and less-than checks. At the EMA,
    only the DCA clock advances without changing the position. The initial
    long-entry bar may also produce a DCA buy.
    """
    if close > ema:
        return (not has_position, dca_due, False)
    if close < ema:
        return (False, False, has_position)
    return (False, False, False)


def investment_due(last_investment_ns: int | None, current_ns: int) -> bool:
    """Determine whether this bar reaches the DCA time using the source's fixed 30 days."""
    return last_investment_ns is None or current_ns - last_investment_ns >= MONTH_NS


class FiftyEmaMonthlyDcaConfig(StrategyConfig, frozen=True):
    """Configuration for a 50-period EMA trend filter and fixed 30-day DCA."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 50
    dca_amount: PositiveFloat = 100_000.0
    warmup_days: PositiveInt = 100


class FiftyEmaMonthlyDca(Strategy):
    """Hold long above the daily EMA and add a fixed notional every 30 days.

    The source declares ``cash_reserve`` but never adds to it, so the initial
    entry uses only current account equity. It does not simulate the described
    but unimplemented reserve accumulation. The source has no separate stop or
    target; a close below the EMA is the only exit.
    """

    def __init__(self, config: FiftyEmaMonthlyDcaConfig) -> None:
        super().__init__(config)
        required = config.bar_type.spec.timedelta * config.ema_period
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}; at least {required} required")

        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self._last_investment_ns: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        # History only warms the EMA; the DCA clock starts at the frozen backtest's first bar.
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.ema.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self.ema.update_raw(close)
        if not self.ema.initialized:
            return

        due = investment_due(self._last_investment_ns, bar.ts_event)
        if due:
            # Pine resets time inside and outside the trend, so downtrends do not accumulate months.
            self._last_investment_ns = bar.ts_event

        has_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        open_initial, add_dca, close_all = bar_action(
            close=close,
            ema=self.ema.value,
            has_position=has_position,
            dca_due=due,
        )

        if close_all:
            if not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        if open_initial:
            equity = self._account_equity()
            if equity is not None:
                self._submit_notional(equity, close)
        if add_dca:
            # As with Pine strategy.order, the initial entry bar may also submit a DCA order.
            self._submit_notional(float(self.config.dca_amount), close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _account_equity(self) -> float | None:
        """Return total settlement-currency equity, or ``None`` if account data is missing."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None
        return balance.as_double()

    def _submit_notional(self, notional: float, price: float) -> None:
        """Convert cash notional to exchange-precision quantity and submit a market buy."""
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        raw_qty = notional / (price * multiplier)
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_qty}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self._last_investment_ns = None

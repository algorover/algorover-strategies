from decimal import Decimal, ROUND_DOWN

from nautilus_trader.config import PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import BarAggregation, OrderSide, PositionSide, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.trading.strategy import Strategy


NANOSECONDS_PER_MINUTE = 60_000_000_000
MINIMUM_ORDER_KRW = Decimal("5000")


class KrwUsdtMinuteCycleConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    quantity_usdt: PositiveInt = 4
    buy_price_buffer_bps: PositiveInt = 20


class KrwUsdtMinuteCycle(Strategy):
    def __init__(self, config: KrwUsdtMinuteCycleConfig) -> None:
        super().__init__(config)
        self.instrument: CurrencyPair | None = None
        self.last_minute = -1

    def on_start(self) -> None:
        # Any venue's USDT/KRW spot pair works. The venue and the bar source (EXTERNAL candles, or
        # INTERNAL bars a venue without a candle stream aggregates from trades) come from the run.
        instrument = self.cache.instrument(self.config.instrument_id)
        bar_type = self.config.bar_type
        spec = bar_type.spec
        if (
            not isinstance(instrument, CurrencyPair)
            or instrument.base_currency.code != "USDT"
            or instrument.quote_currency.code != "KRW"
        ):
            raise ValueError(f"KRW/USDT minute cycle needs USDT/KRW spot, got {self.config.instrument_id}")
        if (
            bar_type.instrument_id != instrument.id
            or spec.step != 1
            or spec.aggregation != BarAggregation.MINUTE
            or spec.price_type != PriceType.LAST
        ):
            raise ValueError(f"KRW/USDT minute cycle needs one-minute LAST bars of {instrument.id}, got {bar_type}")
        self.instrument = instrument
        self.subscribe_bars(bar_type)

    def on_bar(self, bar: Bar) -> None:
        instrument = self.instrument
        if instrument is None or bar.bar_type != self.config.bar_type:
            return
        minute = bar.ts_event // NANOSECONDS_PER_MINUTE
        if minute <= self.last_minute:
            return
        self.last_minute = minute

        scope = {"instrument_id": instrument.id, "strategy_id": self.id}
        open_orders = self.cache.orders_open(**scope)
        if open_orders or self.cache.orders_inflight(**scope):
            for order in open_orders:
                if order.side == OrderSide.BUY and not order.is_pending_cancel:
                    self.cancel_order(order)
            return

        positions = self.cache.positions_open(**scope)
        if len(positions) > 1 or any(position.side != PositionSide.LONG for position in positions):
            self.log.error("This spot strategy requires a single net long position.")
            self.stop()
            return

        close = bar.close.as_decimal()
        if positions:
            position = positions[0]
            if position.quantity.as_decimal() * close >= MINIMUM_ORDER_KRW:
                self.close_position(position, reduce_only=False)
            return

        tick = instrument.price_increment.as_decimal()
        limit_cap = close * (1 + Decimal(self.config.buy_price_buffer_bps) / 10_000)
        limit = (limit_cap / tick).to_integral_value(rounding=ROUND_DOWN) * tick
        quantity = Decimal(self.config.quantity_usdt)
        if quantity * close < MINIMUM_ORDER_KRW:
            return
        self.submit_order(self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=instrument.make_qty(quantity),
            price=instrument.make_price(limit),
        ))

    def on_stop(self) -> None:
        if self.instrument is not None:
            self.unsubscribe_bars(self.config.bar_type)

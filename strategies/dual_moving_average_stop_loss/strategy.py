from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce, TriggerType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def stop_levels(
    average: float,
    long_shift_pct: float,
    short_shift_pct: float,
) -> tuple[float, float]:
    """Return the buy-stop and sell-stop levels around the moving average."""
    return (
        average * (1.0 + long_shift_pct / 100.0),
        average * (1.0 + short_shift_pct / 100.0),
    )


class DualMovingAverageStopLossConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_enabled: bool = True
    short_enabled: bool = False
    ma_length: PositiveInt = 50
    long_shift_pct: float = 5.0
    short_shift_pct: float = -5.0
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60


class DualMovingAverageStopLoss(Strategy):
    """Submit moving-average-offset stop entries using daily OHLC4 bars.

    FMZ strategy 432211 continuously places a buy stop above an OHLC4 simple
    moving average and, when enabled, a sell stop below it. With pyramiding
    disabled, an opposite stop reverses an existing position while a stop in
    the current position direction is omitted.
    """

    def __init__(self, config: DualMovingAverageStopLossConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.long_shift_pct <= 100.0:
            raise ValueError("long_shift_pct must be between 0 and 100")
        if not -100.0 <= config.short_shift_pct <= 0.0:
            raise ValueError("short_shift_pct must be between -100 and 0")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be no greater than 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._average = SimpleMovingAverage(int(config.ma_length))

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
            self._update_average(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._update_average(bar)
        if not self._average.initialized:
            return

        average = float(self._average.value)
        if average <= 0.0:
            return
        long_stop, short_stop = stop_levels(
            average,
            self.config.long_shift_pct,
            self.config.short_shift_pct,
        )

        # Pine refreshes both entry stops on every completed bar.
        self.cancel_all_orders(self.config.instrument_id)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self.config.long_enabled and not is_long:
            self._submit_stop(OrderSide.BUY, long_stop, reversing=is_short)
        if self.config.short_enabled and not is_short:
            self._submit_stop(OrderSide.SELL, short_stop, reversing=is_long)

    def _update_average(self, bar: Bar) -> None:
        source = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._average.update_raw(source)

    def _submit_stop(self, side: OrderSide, trigger: float, *, reversing: bool) -> None:
        quantity = self._quantity(trigger, include_position=reversing)
        if quantity is None:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(trigger),
            trigger_type=TriggerType.LAST_PRICE,
            time_in_force=TimeInForce.GTC,
        )
        self.submit_order(order)

    def _quantity(self, price: float, *, include_position: bool):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None

        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.instrument.multiplier)
        )
        if include_position:
            raw += sum(
                abs(position.signed_qty)
                for position in self.cache.positions_open(
                    instrument_id=self.config.instrument_id,
                    strategy_id=self.id,
                )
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
        self._average.reset()

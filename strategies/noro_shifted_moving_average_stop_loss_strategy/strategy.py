from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def shifted_entry_price(sma_value: float, long_line_pct: float) -> float:
    """Return the FMZ long limit derived from the OHLC4 SMA."""
    return sma_value * (1.0 + long_line_pct / 100.0)


def long_exit_prices(
    average_entry: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float, float]:
    """Return ``(take_profit, stop_loss)`` for an open long position."""
    return (
        average_entry * (1.0 + take_profit_pct / 100.0),
        average_entry * (1.0 - stop_loss_pct / 100.0),
    )


class NoroShiftedMovingAverageStopLossStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 3
    long_line_pct: float = -5.0
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 2.0
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class NoroShiftedMovingAverageStopLossStrategy(Strategy):
    """Long-only OHLC4 SMA pullback strategy with fixed entry-based exits.

    Each completed source bar refreshes one GTC buy limit at the shifted
    three-bar OHLC4 average while flat. An open long closes when a later bar
    reaches either percentage level derived from the actual average entry.
    """

    def __init__(self, config: NoroShiftedMovingAverageStopLossStrategyConfig) -> None:
        super().__init__(config)
        if config.long_line_pct <= -100.0:
            raise ValueError("long_line_pct must be greater than -100")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be less than or equal to 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_sma(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._update_sma(bar)
        if not self._sma.initialized:
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            self.cancel_all_orders(self.config.instrument_id)
            average_entry = self._average_entry()
            if average_entry is None:
                return
            take_profit, stop_loss = long_exit_prices(
                average_entry,
                float(self.config.take_profit_pct),
                float(self.config.stop_loss_pct),
            )
            if (
                bar.high.as_double() >= take_profit
                or bar.low.as_double() <= stop_loss
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            return

        self.cancel_all_orders(self.config.instrument_id)
        entry_price = shifted_entry_price(
            float(self._sma.value),
            float(self.config.long_line_pct),
        )
        quantity = self._quantity(entry_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                price=self.instrument.make_price(entry_price),
                time_in_force=TimeInForce.GTC,
            ),
        )

    def _update_sma(self, bar: Bar) -> None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._sma.update_raw(ohlc4)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw_quantity = balance.as_double() * float(self.config.notional_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()

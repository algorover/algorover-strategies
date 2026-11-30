from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def active_envelopes(values: tuple[float, ...]) -> tuple[float, ...]:
    """Return positive envelope percentages in their configured order."""
    return tuple(value for value in values if value > 0.0)


def envelope_levels(base: float, percentages: tuple[float, ...]) -> tuple[tuple[float, float], ...]:
    """Return lower and upper limit prices for every active envelope."""
    return tuple((base * (1.0 - value), base * (1.0 + value)) for value in percentages)


class _RollingSma:
    """Maintain the PineScript simple moving average over OHLC4 values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class DynamicEnvelopeMovingAverageConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ dynamic envelope moving-average strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_window: PositiveInt = 5
    envelope_1_pct: float = 0.05
    envelope_2_pct: float = 0.10
    envelope_3_pct: float = 0.15
    envelope_4_pct: float = 0.0
    envelope_5_pct: float = 0.0
    use_longs: bool = True
    use_shorts: bool = True
    fallback_equity: float = 1000.0
    warmup_days: PositiveInt = 1


class DynamicEnvelopeMovingAverage(Strategy):
    """Bar-based migration of the FMZ strategy 441081."""

    def __init__(self, config: DynamicEnvelopeMovingAverageConfig) -> None:
        super().__init__(config)
        configured = (
            config.envelope_1_pct,
            config.envelope_2_pct,
            config.envelope_3_pct,
            config.envelope_4_pct,
            config.envelope_5_pct,
        )
        if any(value < 0.0 or value >= 1.0 for value in configured):
            raise ValueError("Envelope percentages must be at least zero and less than one")
        if not config.use_longs and not config.use_shorts:
            raise ValueError("At least one position direction must be enabled")
        if config.fallback_equity <= 0.0:
            raise ValueError("Fallback equity must be positive")
        self.percentages = active_envelopes(configured)
        if not self.percentages:
            raise ValueError("At least one envelope percentage must be positive")
        self.instrument: Instrument | None = None
        self.sma = _RollingSma(config.ma_window)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_average(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._update_average(bar)
        if not self.sma.initialized:
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_position_exits(self.sma.value)
        self._submit_entry_ladder(self.sma.value)

    def _update_average(self, bar: Bar) -> None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self.sma.update_raw(ohlc4)

    def _current_equity(self) -> float:
        """Return quote-currency account equity or the source initial capital fallback."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            return self.config.fallback_equity
        balance = account.balance_total(self.instrument.quote_currency)
        return balance.as_double() if balance is not None else self.config.fallback_equity

    def _submit_entry_ladder(self, base: float) -> None:
        assert self.instrument is not None
        equity_share = self._current_equity() / len(self.percentages)
        for lower, upper in envelope_levels(base, self.percentages):
            if self.config.use_longs:
                self._submit_limit(OrderSide.BUY, lower, equity_share / lower, reduce_only=False)
            if self.config.use_shorts:
                self._submit_limit(OrderSide.SELL, upper, equity_share / upper, reduce_only=False)

    def _submit_position_exits(self, base: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            side = OrderSide.SELL if position.is_long else OrderSide.BUY
            self._submit_limit(
                side,
                base,
                position.quantity.as_double(),
                reduce_only=True,
            )

    def _submit_limit(
        self,
        side: OrderSide,
        price_value: float,
        quantity_value: float,
        *,
        reduce_only: bool,
    ) -> None:
        assert self.instrument is not None
        try:
            price = self.instrument.make_price(price_value)
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
        except ValueError:
            self.log.warning("Skipped an envelope order that is below instrument precision")
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
            reduce_only=reduce_only,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.sma.reset()

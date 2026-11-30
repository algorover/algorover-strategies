from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineSmma:
    """Track Pine SMMA values using an SMA seed followed by recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, source: float) -> float | None:
        """Return the current SMMA, or None before the SMA seed is complete."""
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + source) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class PineRma:
    """Track Pine RMA values using an SMA seed followed by recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, source: float) -> float | None:
        """Return the current RMA, or None before the SMA seed is complete."""
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + source) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


@dataclass(frozen=True)
class SmmaSignal:
    """Describe crossover signals and risk levels calculated at one bar close."""

    long_entry: bool
    short_entry: bool
    long_stop: float
    short_stop: float
    long_take_profit: float | None
    short_take_profit: float | None


class SmmaCrossoverState:
    """Reproduce the source SMMA, ATR, crossover, and fixed target calculations."""

    def __init__(
        self,
        *,
        smma_length: int,
        atr_length: int,
        atr_multiplier: float,
        long_take_profit_points: float,
        short_take_profit_points: float,
    ) -> None:
        self.smma = PineSmma(smma_length)
        self.atr = PineRma(atr_length)
        self.atr_multiplier = atr_multiplier
        self.long_take_profit_points = long_take_profit_points
        self.short_take_profit_points = short_take_profit_points
        self.previous_close: float | None = None
        self.previous_smma: float | None = None
        self.previous_true_range_close: float | None = None
        self.long_take_profit: float | None = None
        self.short_take_profit: float | None = None

    def update(self, *, high: float, low: float, close: float) -> SmmaSignal | None:
        """Return source conditions and levels after consuming a completed OHLC bar."""
        if self.previous_true_range_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_true_range_close),
                abs(low - self.previous_true_range_close),
            )
        self.previous_true_range_close = close

        smma = self.smma.update(close)
        atr = self.atr.update(true_range)
        if smma is None or atr is None:
            if smma is not None:
                self.previous_close = close
                self.previous_smma = smma
            return None

        long_entry = (
            self.previous_close is not None
            and self.previous_smma is not None
            and close > smma
            and self.previous_close <= self.previous_smma
        )
        short_entry = (
            self.previous_close is not None
            and self.previous_smma is not None
            and close < smma
            and self.previous_close >= self.previous_smma
        )
        if long_entry:
            self.long_take_profit = close + self.long_take_profit_points
        if short_entry:
            self.short_take_profit = close - self.short_take_profit_points

        self.previous_close = close
        self.previous_smma = smma
        return SmmaSignal(
            long_entry=long_entry,
            short_entry=short_entry,
            long_stop=smma - atr * self.atr_multiplier,
            short_stop=smma + atr * self.atr_multiplier,
            long_take_profit=self.long_take_profit,
            short_take_profit=self.short_take_profit,
        )

    def reset(self) -> None:
        self.smma.reset()
        self.atr.reset()
        self.previous_close = None
        self.previous_smma = None
        self.previous_true_range_close = None
        self.long_take_profit = None
        self.short_take_profit = None


class DualDirectionSmmaCrossoverConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ dual-direction SMMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    smma_length: PositiveInt = 17
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 0.75
    long_take_profit_points: PositiveFloat = 1150.0
    short_take_profit_points: PositiveFloat = 1500.0
    position_size_pct: PositiveFloat = 200.0
    warmup_days: PositiveInt = 4


class DualDirectionSmmaCrossover(Strategy):
    """Trade both crossover directions with dynamic ATR stops and fixed targets."""

    def __init__(self, config: DualDirectionSmmaCrossoverConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal_state = SmmaCrossoverState(
            smma_length=config.smma_length,
            atr_length=config.atr_length,
            atr_multiplier=config.atr_multiplier,
            long_take_profit_points=config.long_take_profit_points,
            short_take_profit_points=config.short_take_profit_points,
        )
        self._active_long_stop: float | None = None
        self._active_short_stop: float | None = None
        self._active_long_take_profit: float | None = None
        self._active_short_take_profit: float | None = None
        self._desired_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        risk_exit = self._risk_exit_touched(bar, is_long=is_long, is_short=is_short)
        signal = self._update(bar)
        if signal is None or self._has_pending():
            return

        if risk_exit:
            self._desired_side = None
        if signal.long_entry:
            self._desired_side = OrderSide.BUY
        elif signal.short_entry:
            self._desired_side = OrderSide.SELL

        if risk_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_long and self._desired_side == OrderSide.SELL:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short and self._desired_side == OrderSide.BUY:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and not is_short and self._desired_side is not None:
            self._enter(self._desired_side, bar.close.as_double())

        self._active_long_stop = signal.long_stop
        self._active_short_stop = signal.short_stop
        self._active_long_take_profit = signal.long_take_profit
        self._active_short_take_profit = signal.short_take_profit

    def _update(self, bar: Bar) -> SmmaSignal | None:
        return self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _risk_exit_touched(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        """Check levels emitted on the prior close, matching Pine order timing."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return (
                self._active_long_stop is not None
                and low <= self._active_long_stop
            ) or (
                self._active_long_take_profit is not None
                and high >= self._active_long_take_profit
            )
        if is_short:
            return (
                self._active_short_stop is not None
                and high >= self._active_short_stop
            ) or (
                self._active_short_take_profit is not None
                and low <= self._active_short_take_profit
            )
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            self.log.error(f"Quote balance unavailable: {self.instrument.quote_currency}")
            return
        notional = balance.as_double() * float(self.config.position_size_pct) / 100.0
        try:
            quantity = self.instrument.make_qty(notional / close, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._active_long_stop = None
        self._active_short_stop = None
        self._active_long_take_profit = None
        self._active_short_take_profit = None
        self._desired_side = None

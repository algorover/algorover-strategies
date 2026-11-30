from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class PineEma:
    """Calculate an EMA recursively from the first value like Pine ta.ema."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self.value = None


@dataclass(frozen=True)
class CrossSignals:
    """Return UT Bot crossover events for one completed bar."""

    buy: bool
    sell: bool


@dataclass(frozen=True)
class TradeLevels:
    """Return fixed stop, breakeven trigger, and target levels for an entry."""

    stop: float
    breakeven: float
    take_profit: float


def calculate_trailing_stop(
    previous_stop: float | None,
    previous_source: float | None,
    source: float,
    atr: float,
    key_value: float,
) -> float:
    """Return the recursive UT Bot stop using the source branch ordering."""
    prior_stop = previous_stop if previous_stop is not None else 0.0
    loss = key_value * atr
    if previous_source is not None and source > prior_stop and previous_source > prior_stop:
        return max(prior_stop, source - loss)
    if previous_source is not None and source < prior_stop and previous_source < prior_stop:
        return min(prior_stop, source + loss)
    if source > prior_stop:
        return source - loss
    return source + loss


def evaluate_crosses(
    previous_source: float | None,
    previous_stop: float | None,
    source: float,
    stop: float,
) -> CrossSignals:
    """Evaluate the strict current and inclusive previous crossover tests."""
    if previous_source is None or previous_stop is None:
        return CrossSignals(buy=False, sell=False)
    return CrossSignals(
        buy=source > stop and previous_source <= previous_stop,
        sell=source < stop and previous_source >= previous_stop,
    )


def build_trade_levels(
    side: PositionSide,
    entry: float,
    atr: float,
    atr_multiplier: float,
    breakeven_reward: float,
    take_profit_reward: float,
) -> TradeLevels:
    """Build the source's current-candle ATR risk levels."""
    distance = atr * atr_multiplier
    if side == 1:
        return TradeLevels(
            stop=entry - distance,
            breakeven=entry + distance * breakeven_reward,
            take_profit=entry + distance * take_profit_reward,
        )
    if side == -1:
        return TradeLevels(
            stop=entry + distance,
            breakeven=entry - distance * breakeven_reward,
            take_profit=entry - distance * take_profit_reward,
        )
    raise ValueError("side must be long or short")


def risk_sized_quantity(equity: float, risk_percent: float, stop_distance: float) -> float:
    """Return units that risk the configured equity percentage at the stop."""
    if equity <= 0.0 or stop_distance <= 0.0:
        return 0.0
    return equity * (risk_percent / 100.0) / stop_distance


class MovingAverageBollingerBandsBreakoutConfig(StrategyConfig, frozen=True):
    """Configuration preserving representable defaults from FMZ 434686."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 200
    ut_atr_period: PositiveInt = 1
    ut_key_value: PositiveFloat = 3.0
    stop_atr_period: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 1.5
    risk_percent: PositiveFloat = 2.5
    breakeven_reward_long: PositiveFloat = 0.75
    take_profit_reward_long: PositiveFloat = 3.0
    breakeven_reward_short: PositiveFloat = 0.75
    take_profit_reward_short: PositiveFloat = 3.0
    take_profit_percent: PositiveFloat = 50.0
    long_positions: bool = True
    short_positions: bool = True
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1


class MovingAverageBollingerBandsBreakoutStrategy(Strategy):
    """Trade hourly UT Bot crossovers filtered by the 200-period EMA."""

    def __init__(self, config: MovingAverageBollingerBandsBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.ema = PineEma(config.ema_period)
        self.ut_atr = WilderAtr(config.ut_atr_period)
        self.stop_atr = WilderAtr(config.stop_atr_period)
        self._previous_source: float | None = None
        self._trailing_stop: float | None = None
        self._active_side: PositionSide = 0
        self._entry_price: float | None = None
        self._levels: TradeLevels | None = None
        self._breakeven_armed = False
        self._take_profit_taken = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.ema.update(close)
        self.ut_atr.update(high, low, close)
        self.stop_atr.update(high, low, close)
        if self.ut_atr.value is None:
            self._previous_source = close
            return

        previous_stop = self._trailing_stop
        stop = calculate_trailing_stop(
            previous_stop,
            self._previous_source,
            close,
            self.ut_atr.value,
            float(self.config.ut_key_value),
        )
        signals = evaluate_crosses(self._previous_source, previous_stop, close, stop)
        self._previous_source = close
        self._trailing_stop = stop
        if not allow_orders or self.ema.value is None or self.stop_atr.value is None:
            return

        self._manage_open_position(high, low, close, signals)
        if signals.buy and close > self.ema.value and self.config.long_positions:
            self._enter(1, close)
        elif signals.sell and close < self.ema.value and self.config.short_positions:
            self._enter(-1, close)

    def _manage_open_position(
        self,
        high: float,
        low: float,
        close: float,
        signals: CrossSignals,
    ) -> None:
        if self._active_side == 0 or self._levels is None or self._entry_price is None:
            return
        stop = self._entry_price if self._breakeven_armed else self._levels.stop
        stop_hit = low <= stop if self._active_side == 1 else high >= stop
        target_hit = high >= self._levels.take_profit if self._active_side == 1 else low <= self._levels.take_profit
        breakeven_hit = high > self._levels.breakeven if self._active_side == 1 else low < self._levels.breakeven
        opposite_profitable = (
            self._active_side == 1 and signals.sell and close > self._entry_price
        ) or (
            self._active_side == -1 and signals.buy and close < self._entry_price
        )
        if stop_hit or opposite_profitable:
            self._close_position()
            return
        if target_hit and not self._take_profit_taken:
            self._close_fraction(float(self.config.take_profit_percent) / 100.0)
            self._take_profit_taken = True
        if breakeven_hit:
            self._breakeven_armed = True

    def _enter(self, side: PositionSide, close: float) -> None:
        if side == self._active_side:
            return
        if self._active_side != 0:
            self._close_position()
        assert self.instrument is not None
        assert self.stop_atr.value is not None
        levels = build_trade_levels(
            side,
            close,
            self.stop_atr.value,
            float(self.config.stop_atr_multiplier),
            float(self.config.breakeven_reward_long if side == 1 else self.config.breakeven_reward_short),
            float(self.config.take_profit_reward_long if side == 1 else self.config.take_profit_reward_short),
        )
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account not found: {self.config.instrument_id.venue}")
            return
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            return
        raw_quantity = risk_sized_quantity(
            balance.as_double(),
            float(self.config.risk_percent),
            abs(close - levels.stop),
        )
        if self._submit_market_order(side, raw_quantity, reduce_only=False):
            self._active_side = side
            self._entry_price = close
            self._levels = levels
            self._breakeven_armed = False
            self._take_profit_taken = False

    def _close_fraction(self, fraction: float) -> None:
        quantity = self._open_quantity() * min(max(fraction, 0.0), 1.0)
        if quantity > 0.0:
            self._submit_market_order(-self._active_side, quantity, reduce_only=True)

    def _close_position(self) -> None:
        quantity = self._open_quantity()
        if quantity > 0.0:
            self._submit_market_order(-self._active_side, quantity, reduce_only=True)
        self._active_side = 0
        self._entry_price = None
        self._levels = None
        self._breakeven_armed = False
        self._take_profit_taken = False

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_market_order(
        self,
        side: PositionSide,
        raw_quantity: float,
        *,
        reduce_only: bool,
    ) -> bool:
        assert self.instrument is not None
        if raw_quantity <= 0.0:
            return False
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
            reduce_only=reduce_only,
        )
        self.submit_order(order)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.ut_atr.reset()
        self.stop_atr.reset()
        self._previous_source = None
        self._trailing_stop = None
        self._active_side = 0
        self._entry_price = None
        self._levels = None
        self._breakeven_armed = False
        self._take_profit_taken = False

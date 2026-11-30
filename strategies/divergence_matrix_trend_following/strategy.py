from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from decimal import ROUND_FLOOR
from decimal import ROUND_HALF_UP

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def round_to_cents(value: float) -> float:
    """Return Pine's positive-price, half-up rounding to two decimal places."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


class WilderRsi:
    """Incrementally reproduce Pine RSI using Wilder's smoothed averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Consume one close and return RSI after the required warm-up."""
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


@dataclass(frozen=True)
class MatrixDecision:
    """Describe the next source target size and whether its anchor resets."""

    target_size: float
    reset_anchor: bool
    reason: str


def decide_target_size(
    *,
    position_size: float,
    entry_size: float,
    max_size: float,
    adjustment_size: float,
    level: int,
    market_rsi: float,
    trend_rsi: int,
    previous_trend_rsi: int,
    trade_short: bool,
    close: float,
    entry_price: float,
    matrix_price: float,
) -> MatrixDecision | None:
    """Return the first transaction selected by the Pine source priority chain."""
    if trend_rsi == 1 and previous_trend_rsi == -1 and position_size <= 0.0:
        return MatrixDecision(entry_size, True, "trend_reversal_up")
    if (
        trend_rsi == -1
        and previous_trend_rsi == 1
        and position_size >= 0.0
        and trade_short
    ):
        return MatrixDecision(-entry_size, True, "trend_reversal_down")

    matrix_position = 0.0
    if position_size > 0.0:
        matrix_position = (-level * adjustment_size) + entry_size
    elif position_size < 0.0:
        matrix_position = (-level * adjustment_size) - entry_size

    reset_long = (
        position_size > 0.0
        and close - entry_price > matrix_price
        and market_rsi < 0.0
        and position_size != entry_size
    )
    if reset_long:
        return MatrixDecision(entry_size, True, "reset_long")
    reset_short = (
        position_size < 0.0
        and entry_price - close > matrix_price
        and market_rsi > 0.0
        and position_size != -entry_size
    )
    if reset_short:
        return MatrixDecision(-entry_size, True, "reset_short")

    if (
        position_size > 0.0
        and matrix_position > position_size
        and market_rsi < 0.0
        and matrix_position <= max_size
    ):
        return MatrixDecision(matrix_position, False, "increase_long")
    if position_size > 0.0 and matrix_position < position_size and market_rsi > 0.0:
        return MatrixDecision(matrix_position, False, "decrease_long")
    if (
        position_size < 0.0
        and matrix_position < position_size
        and market_rsi > 0.0
        and matrix_position >= -max_size
    ):
        return MatrixDecision(matrix_position, False, "increase_short")
    if position_size < 0.0 and matrix_position > position_size and market_rsi < 0.0:
        return MatrixDecision(matrix_position, False, "decrease_short")
    if (
        trend_rsi == -1
        and previous_trend_rsi == 1
        and position_size >= 0.0
        and not trade_short
    ):
        return MatrixDecision(0.0, True, "flatten_position")
    return None


class DivergenceMatrixTrendFollowingConfig(StrategyConfig, frozen=True):
    """Configuration for the daily dual-RSI matrix sizing strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    entry_size: PositiveFloat = 1.0
    max_size: PositiveFloat = 10000.0
    matrix_interval_percent: PositiveFloat = 2.0
    matrix_price_overwrite: float = 0.0
    adjustment_size: PositiveFloat = 1000.0
    trade_short: bool = True
    rsi_period: PositiveInt = 14
    rsi_overbought: float = 65.0
    rsi_oversold: float = 30.0
    trend_rsi_period: PositiveInt = 14
    trend_rsi_overbought: float = 64.0
    trend_rsi_oversold: float = 30.0
    warmup_days: PositiveInt = 30


class DivergenceMatrixTrendFollowing(Strategy):
    """Faithful daily-bar migration of FMZ strategy 435153."""

    def __init__(self, config: DivergenceMatrixTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.matrix_price_overwrite < 0.0:
            raise ValueError("matrix_price_overwrite must be non-negative")
        if config.max_size < config.entry_size:
            raise ValueError("max_size must be at least entry_size")
        self.instrument: Instrument | None = None
        self.fast_rsi = WilderRsi(config.rsi_period)
        self.slow_rsi = WilderRsi(config.trend_rsi_period)
        self.trend_rsi = 0
        self.position_size = 0.0
        self.entry_price = 0.0
        self.matrix_price = 0.0
        self.level = 0
        self.level_price = 0.0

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
            self._update_rsi(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        fast_rsi, previous_trend = self._update_rsi(close)
        if fast_rsi is None:
            return
        market_rsi = 0.0
        if fast_rsi < self.config.rsi_oversold:
            market_rsi = fast_rsi - self.config.rsi_oversold
        elif fast_rsi > self.config.rsi_overbought:
            market_rsi = fast_rsi - self.config.rsi_overbought

        self._update_matrix_level(bar)
        decision = decide_target_size(
            position_size=self.position_size,
            entry_size=self.config.entry_size,
            max_size=self.config.max_size,
            adjustment_size=self.config.adjustment_size,
            level=self.level,
            market_rsi=market_rsi,
            trend_rsi=self.trend_rsi,
            previous_trend_rsi=previous_trend,
            trade_short=self.config.trade_short,
            close=close,
            entry_price=self.entry_price,
            matrix_price=self.matrix_price,
        )
        if decision is None or decision.target_size == self.position_size:
            return
        if self._has_orders():
            return
        if not self._submit_target(decision.target_size):
            return
        self.position_size = decision.target_size
        if decision.reset_anchor:
            self.entry_price = round_to_cents(close)
            self.matrix_price = (
                self.config.matrix_price_overwrite
                if self.config.matrix_price_overwrite > 0.0
                else round_to_cents(
                    self.config.matrix_interval_percent / 100.0 * self.entry_price
                )
            )
            self.level = 0
            self.level_price = self.entry_price

    def _update_rsi(self, close: float) -> tuple[float | None, int]:
        fast = self.fast_rsi.update(close)
        slow = self.slow_rsi.update(close)
        previous_trend = self.trend_rsi
        if slow is not None:
            if slow > self.config.trend_rsi_overbought:
                self.trend_rsi = -1
            elif slow < self.config.trend_rsi_oversold:
                self.trend_rsi = 1
        return fast, previous_trend

    def _update_matrix_level(self, bar: Bar) -> None:
        if self.position_size == 0.0 or self.matrix_price <= 0.0:
            return
        close = bar.close.as_double()
        if close > self.level_price:
            change = (bar.high.as_double() - self.level_price) / self.matrix_price
            self.level += int(Decimal(str(change)).to_integral_value(rounding=ROUND_FLOOR))
        elif close < self.level_price:
            change = (bar.low.as_double() - self.level_price) / self.matrix_price
            self.level += -int(Decimal(str(-change)).to_integral_value(rounding=ROUND_FLOOR))
        self.level_price = self.entry_price + self.level * self.matrix_price

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_target(self, target_size: float) -> bool:
        """Submit the delta to a source target size and report acceptance locally."""
        assert self.instrument is not None
        delta = target_size - self.position_size
        side = OrderSide.BUY if delta > 0.0 else OrderSide.SELL
        try:
            quantity = self.instrument.make_qty(abs(delta), round_down=True)
        except ValueError:
            self.log.warning("Calculated matrix quantity is outside instrument limits")
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_rsi = WilderRsi(self.config.rsi_period)
        self.slow_rsi = WilderRsi(self.config.trend_rsi_period)
        self.trend_rsi = 0
        self.position_size = 0.0
        self.entry_price = 0.0
        self.matrix_price = 0.0
        self.level = 0
        self.level_price = 0.0

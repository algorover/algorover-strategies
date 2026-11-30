from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class TrueRangeAverages:
    """Maintain Pine-compatible simple and Wilder true-range averages."""

    def __init__(self, atr_period: int, volatility_period: int = 20) -> None:
        if atr_period <= 0 or volatility_period <= 0:
            raise ValueError("periods must be positive")
        self.atr_period = atr_period
        self.volatility_period = volatility_period
        self.wilder_value: float | None = None
        self.atr_sma: float | None = None
        self.volatility_sma: float | None = None
        self._atr_values: deque[float] = deque(maxlen=atr_period)
        self._volatility_values: deque[float] = deque(maxlen=volatility_period)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._atr_values.append(true_range)
        self._volatility_values.append(true_range)
        if len(self._atr_values) == self.atr_period:
            self.atr_sma = sum(self._atr_values) / self.atr_period
            if self.wilder_value is None:
                self.wilder_value = self.atr_sma
            else:
                self.wilder_value = (
                    (self.atr_period - 1) * self.wilder_value + true_range
                ) / self.atr_period
        if len(self._volatility_values) == self.volatility_period:
            self.volatility_sma = sum(self._volatility_values) / self.volatility_period
        self._previous_close = close

    def reset(self) -> None:
        self.wilder_value = None
        self.atr_sma = None
        self.volatility_sma = None
        self._atr_values.clear()
        self._volatility_values.clear()
        self._previous_close = None


class WowTrend:
    """Track the source ATR channel and its confirmed-bar trend state."""

    def __init__(self, multiplier: float) -> None:
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.multiplier = multiplier
        self.trend: PositionSide = 1
        self.previous_trend: PositionSide = 1
        self.up: float | None = None
        self.down: float | None = None
        self._previous_close: float | None = None

    def update(self, source: float, close: float, atr: float) -> None:
        raw_up = source - self.multiplier * atr
        raw_down = source + self.multiplier * atr
        previous_up = self.up if self.up is not None else raw_up
        previous_down = self.down if self.down is not None else raw_down
        previous_close = self._previous_close

        self.up = raw_up
        self.down = raw_down
        if previous_close is not None and previous_close > previous_up:
            self.up = max(raw_up, previous_up)
        if previous_close is not None and previous_close < previous_down:
            self.down = min(raw_down, previous_down)

        self.previous_trend = self.trend
        if self.trend == -1 and close > previous_down:
            self.trend = 1
        elif self.trend == 1 and close < previous_up:
            self.trend = -1
        self._previous_close = close

    def reset(self) -> None:
        self.trend = 1
        self.previous_trend = 1
        self.up = None
        self.down = None
        self._previous_close = None


def divergence_signals(
    *,
    lows: tuple[float, float, float],
    highs: tuple[float, float, float],
    rsi_values: tuple[float, float, float],
) -> tuple[bool, bool]:
    """Return bullish and bearish divergence flags in that order."""
    low_2, low_1, low = lows
    high_2, high_1, high = highs
    rsi_2, rsi_1, rsi = rsi_values
    bullish = low_1 < low_2 and rsi_1 > rsi_2 and low < low_1 and rsi > rsi_1
    bearish = high_1 > high_2 and rsi_1 < rsi_2 and high > high_1 and rsi < rsi_1
    return bullish, bearish


def entry_decision(
    *,
    rsi: float,
    overbought: float,
    oversold: float,
    bullish_divergence: bool,
    bearish_divergence: bool,
    combined_buy: bool,
    combined_sell: bool,
) -> tuple[PositionSide, str | None]:
    """Return the final side and source entry label after Pine statement ordering."""
    side: PositionSide = 0
    label: str | None = None
    if rsi < oversold or bullish_divergence:
        side, label = 1, "Buy"
    if rsi > overbought or bearish_divergence:
        side, label = -1, "Sell"
    if combined_buy:
        side, label = 1, "BUY"
    if combined_sell:
        side, label = -1, "SELL"
    return side, label


def profit_target_reached(
    *,
    side: PositionSide,
    close: float,
    average_price: float,
    position_size: float,
    buy_target: float,
    sell_target: float,
) -> bool:
    """Return whether the source close-based absolute profit target was reached."""
    if side == 1:
        return (close - average_price) * position_size >= buy_target
    if side == -1:
        return (average_price - close) * position_size >= sell_target
    return False


class AiVpsDivergenceTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 476239 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    vps_length: PositiveInt = 11
    vps_overbought: PositiveFloat = 78.0
    vps_oversold: PositiveFloat = 27.0
    capital_per_trade: PositiveFloat = 1000.0
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 1.7
    change_atr: bool = True
    buy_profit_target: PositiveFloat = 1500.0
    sell_profit_target: PositiveFloat = 1000.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1


class AiVpsDivergenceTrendStrategy(Strategy):
    """Run the source RSI divergence, profit target, and WoW trend lifecycle."""

    def __init__(self, config: AiVpsDivergenceTrendConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.vps_length, ma_type=MovingAverageType.WILDER)
        self.true_range = TrueRangeAverages(config.atr_period)
        self.wow_trend = WowTrend(config.atr_multiplier)
        self._lows: deque[float] = deque(maxlen=3)
        self._highs: deque[float] = deque(maxlen=3)
        self._rsi_values: deque[float] = deque(maxlen=3)
        self._entry_label: str | None = None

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
        self.true_range.update(high, low, close)
        self.rsi.update_raw(close)

        selected_atr = (
            self.true_range.wilder_value if self.config.change_atr else self.true_range.atr_sma
        )
        if selected_atr is not None:
            self.wow_trend.update(close, close, selected_atr)

        if not self.rsi.initialized:
            return
        rsi_value = self.rsi.value * 100.0
        self._lows.append(low)
        self._highs.append(high)
        self._rsi_values.append(rsi_value)
        if len(self._rsi_values) < 3:
            return

        bullish, bearish = divergence_signals(
            lows=tuple(self._lows),  # type: ignore[arg-type]
            highs=tuple(self._highs),  # type: ignore[arg-type]
            rsi_values=tuple(self._rsi_values),  # type: ignore[arg-type]
        )
        volatility = self.true_range.volatility_sma
        vps_signal = (
            volatility is not None
            and high - low > 1.5 * volatility
            and self.wow_trend.trend == 1
        )
        combined_buy = (
            self.wow_trend.trend == 1
            and self.wow_trend.previous_trend == -1
            and vps_signal
        )
        combined_sell = (
            self.wow_trend.trend == -1
            and self.wow_trend.previous_trend == 1
            and vps_signal
        )

        if not allow_orders:
            return
        self._close_at_profit_target(close)
        target, label = entry_decision(
            rsi=rsi_value,
            overbought=float(self.config.vps_overbought),
            oversold=float(self.config.vps_oversold),
            bullish_divergence=bullish,
            bearish_divergence=bearish,
            combined_buy=combined_buy,
            combined_sell=combined_sell,
        )
        if target != 0 and target != self._current_side():
            self._entry_label = label
            self._submit_market_target(target, close)

    def _close_at_profit_target(self, close: float) -> None:
        side = self._current_side()
        if side == 0 or self._entry_label not in {"Buy", "Sell"}:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        if profit_target_reached(
            side=side,
            close=close,
            average_price=position.avg_px_open,
            position_size=position.quantity.as_double(),
            buy_target=float(self.config.buy_profit_target),
            sell_target=float(self.config.sell_profit_target),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_label = None

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        assert self.instrument is not None
        current_side = self._current_side()
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if current_side != 0 and current_side != target else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ai_vps_divergence_trend", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="ai_vps_divergence_trend", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        order = self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if target == 1 else OrderSide.SELL, quantity=quantity)
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.true_range.reset()
        self.wow_trend.reset()
        self._lows.clear()
        self._highs.clear()
        self._rsi_values.clear()
        self._entry_label = None

from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kingfisher"


class KingfisherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """RSI + MACD crossover adapted from Senpi's Kingfisher starter strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 78.0
    rsi_oversold: PositiveFloat = 22.0
    min_score: PositiveFloat = 6.0
    use_4h_trend: bool = True
    trend_lookback: PositiveInt = 6
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _MacdHistogram:
    """MACD line minus its signal EMA, with previous histogram for crossover detection."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self.fast_ema = ExponentialMovingAverage(fast)
        self.slow_ema = ExponentialMovingAverage(slow)
        self._signal_period = signal
        self._macd_values: deque[float] = deque(maxlen=max(signal * 4, signal + 5))
        self.histogram = 0.0
        self.prev_histogram = 0.0
        self.macd_line = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and len(self._macd_values) >= self._signal_period
        )

    def update_raw(self, close: float) -> None:
        self.prev_histogram = self.histogram
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return

        self.macd_line = self.fast_ema.value - self.slow_ema.value
        self._macd_values.append(self.macd_line)
        if len(self._macd_values) < self._signal_period:
            return

        signal_line = _ema(list(self._macd_values), self._signal_period)[-1]
        self.histogram = self.macd_line - signal_line

    def reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._macd_values.clear()
        self.histogram = 0.0
        self.prev_histogram = 0.0
        self.macd_line = 0.0


def _ema(values: list[float], period: int) -> list[float]:
    if len(values) < period:
        return []
    multiplier = 2.0 / (period + 1)
    series = [sum(values[:period]) / period]
    for value in values[period:]:
        series.append(value * multiplier + series[-1] * (1.0 - multiplier))
    return series


def _trend_structure(bars: deque[Bar], lookback: int) -> str:
    if len(bars) < lookback:
        return "NEUTRAL"

    recent = list(bars)[-lookback:]
    lows = [bar.low.as_double() for bar in recent]
    highs = [bar.high.as_double() for bar in recent]
    higher_lows = sum(1 for index in range(1, len(lows)) if lows[index] > lows[index - 1])
    lower_highs = sum(1 for index in range(1, len(highs)) if highs[index] < highs[index - 1])
    threshold = (lookback - 1) * 0.6
    if higher_lows >= threshold:
        return "BULLISH"
    if lower_highs >= threshold:
        return "BEARISH"
    return "NEUTRAL"


class Kingfisher(Strategy):
    """Classic RSI + MACD crossover ported from Senpi's Kingfisher starter strategy.

    Entries require a MACD histogram crossover on hourly bars, RSI momentum
    confirmation, and optional 4-hour trend alignment. Positions exit on the
    opposite histogram crossover.

    Strategy Refactor V3: the source ``notional_fraction`` 0.95 of account balance maps
    to ``order_fraction`` 0.95 at venue leverage 1 with a 1.0 envelope; every opening
    goes through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. An opposite crossover only closes (no reversal). The added
    ``stop_loss_pct`` (not in the source) closes when a completed signal bar breaches
    that distance from the actual average entry (so it also covers a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: KingfisherConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        self.macd = _MacdHistogram(config.macd_fast, config.macd_slow, config.macd_signal)
        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self._trend_bars: deque[Bar] = deque(maxlen=config.trend_lookback)

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated_types: list[BarType] = []
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            aggregated_types.append(self.composite_bar_type)
            self.subscribe_bars(self.composite_bar_type)

        if self.config.use_4h_trend:
            if self.trend_composite_bar_type is None:
                self.request_bars(self.trend_bar_type, start=start)
                self.subscribe_bars(self.trend_bar_type)
            elif self.trend_composite_bar_type not in aggregated_types:
                aggregated_types.append(self.trend_composite_bar_type)
                self.subscribe_bars(self.trend_composite_bar_type)

        if aggregated_types:
            self.request_aggregated_bars(aggregated_types, start=start)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def _is_trend_bar(self, bar: Bar) -> bool:
        if not self.config.use_4h_trend:
            return False
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite_bar_type is not None and bar.bar_type == self.trend_composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._update_indicators(bar)
        if not self._indicators_ready():
            return
        in_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = in_long or in_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=in_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            in_long = in_short = False
        if self._has_pending():
            return

        direction = self._macd_direction()
        if direction is None:
            return

        if in_long:
            if direction == "SHORT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if in_short:
            if direction == "LONG":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        close = bar.close.as_double()
        if direction == "LONG" and self._entry_score("LONG") >= self.config.min_score:
            self._enter(OrderSide.BUY, close)
        elif (
            self.config.allow_short
            and direction == "SHORT"
            and self._entry_score("SHORT") >= self.config.min_score
        ):
            self._enter(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> None:
        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return
        if not self._is_signal_bar(bar):
            return

        close = bar.close.as_double()
        self.macd.update_raw(close)
        self.rsi.update_raw(close)

    def _indicators_ready(self) -> bool:
        return self.macd.initialized and self.rsi.initialized

    def _macd_direction(self) -> str | None:
        hist_now = self.macd.histogram
        if hist_now > 0:
            return "LONG"
        if hist_now < 0:
            return "SHORT"
        return None

    def _rsi_reading(self) -> float:
        value = self.rsi.value
        if value <= 1.0:
            return value * 100.0
        return value

    def _entry_score(self, direction: str) -> float:
        hist_now = self.macd.histogram
        hist_prev = self.macd.prev_histogram
        fresh = (direction == "LONG" and hist_prev <= 0) or (direction == "SHORT" and hist_prev >= 0)
        score = 4.0 if fresh else 2.0

        macd_line = self.macd.macd_line
        if (direction == "LONG" and macd_line > 0) or (direction == "SHORT" and macd_line < 0):
            score += 1.0

        rsi_value = self._rsi_reading()
        if direction == "LONG":
            if rsi_value >= self.config.rsi_overbought:
                score -= 1.0
            elif rsi_value >= 50.0:
                score += 2.0
        else:
            if rsi_value <= self.config.rsi_oversold:
                score -= 1.0
            elif rsi_value <= 50.0:
                score += 2.0

        if self.config.use_4h_trend:
            trend = _trend_structure(self._trend_bars, self.config.trend_lookback)
            if trend != "NEUTRAL":
                aligned = (direction == "LONG" and trend == "BULLISH") or (
                    direction == "SHORT" and trend == "BEARISH"
                )
                score += 2.0 if aligned else -1.0

        return score

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)
        if self.config.use_4h_trend:
            self.unsubscribe_bars(self.trend_composite_bar_type or self.trend_bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.rsi.reset()
        self._trend_bars.clear()
        self._exit_pending = False

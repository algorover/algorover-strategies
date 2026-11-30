from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-wavetrend-fibonacci"


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-style EMA value, seeded by the first sample."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def wave_trend_ci(*, average_price: float, esa: float, deviation: float) -> float:
    """Return the WaveTrend channel index, using zero for a flat channel."""
    if deviation == 0.0:
        return 0.0
    return (average_price - esa) / (0.015 * deviation)


def crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    return previous_a <= previous_b and a > b


def crossed_under(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    return previous_a >= previous_b and a < b


def fibonacci_levels(low: float, high: float) -> tuple[float, float, float]:
    """Return the source 38.2%, 50%, and 61.8% retracement levels."""
    price_range = high - low
    return (
        low + 0.382 * price_range,
        low + 0.500 * price_range,
        low + 0.618 * price_range,
    )


def bracket_prices(
    *,
    close: float,
    pip_value: float,
    take_profit_pips: float,
    stop_loss_pips: float,
    is_long: bool,
) -> tuple[float, float]:
    """Return ``(take_profit, stop_loss)`` around the latest bar close."""
    direction = 1.0 if is_long else -1.0
    take_profit = close + direction * take_profit_pips * pip_value
    stop_loss = close - direction * stop_loss_pips * pip_value
    return take_profit, stop_loss


def entry_signals(
    *,
    rsi: float,
    close: float,
    fib_levels: tuple[float, float, float],
    cross_up: bool,
    cross_down: bool,
    rsi_oversold: float,
    rsi_overbought: float,
) -> tuple[bool, bool]:
    """Return ``(buy, sell)`` after applying every FMZ signal condition."""
    below_all_fib_levels = all(close < level for level in fib_levels)
    above_all_fib_levels = all(close > level for level in fib_levels)
    buy = rsi < rsi_oversold and below_all_fib_levels and cross_up
    sell = rsi > rsi_overbought and above_all_fib_levels and cross_down
    return buy, sell


class WilderRsi:
    """Incremental Wilder RSI matching Pine ``ta.rsi`` initialization."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def value(self) -> float | None:
        if self.average_gain is None or self.average_loss is None:
            return None
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        if self.average_gain == 0.0:
            return 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self.average_gain = sum(self._seed_gains) / self.period
                self.average_loss = sum(self._seed_losses) / self.period
            return self.value

        weight = self.period - 1
        self.average_gain = (self.average_gain * weight + gain) / self.period
        self.average_loss = (self.average_loss * weight + loss) / self.period
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self.average_gain = None
        self.average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()


class DynamicWaveTrendFibonacciConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 10
    average_length: PositiveInt = 21
    wave_trend_sma_length: PositiveInt = 4
    over_bought_level_1: float = 60.0
    over_bought_level_2: float = 53.0
    over_sold_level_1: float = -60.0
    over_sold_level_2: float = -53.0
    rsi_length: PositiveInt = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    pip_ticks: PositiveFloat = 10.0
    long_take_profit_pips: PositiveFloat = 300.0
    long_stop_loss_pips: PositiveFloat = 700.0
    short_take_profit_pips: PositiveFloat = 3500.0
    short_stop_loss_pips: PositiveFloat = 7000.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 49999.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0372
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.045


class DynamicWaveTrendFibonacci(Strategy):
    """FMZ 478711 WaveTrend, cumulative Fibonacci, and RSI strategy.

    The source runs on one-hour bars. WaveTrend crossovers are confirmed by
    Wilder RSI and cumulative extrema-based Fibonacci levels. Exit distances
    are derived from the instrument tick size and refreshed from each
    completed bar close.

    Managed runtime contract (Strategy Refactor V3): one netting position.
    Openings are sized by the shared capital-fraction decision against the
    Runtime exposure snapshot (the source fixed 1-unit size maps to
    ``order_fraction``). An opposite signal closes the open position
    reduce-only first and opens only in ``on_position_closed`` once flat with
    no working orders. The added ``stop_loss_pct`` loss exit (not in the
    source) and the source tick exits close reduce-only and latch (cancel
    orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-26: V3 managed sizing, close-then-open reversal,
    stop_loss_pct from the actual average entry, exit latch.
    """

    def __init__(self, config: DynamicWaveTrendFibonacciConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.long_stop_loss_pips < 1.0 or config.short_stop_loss_pips < 1.0:
            raise ValueError("stop loss pips must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._deviation: float | None = None
        self._wt1: float | None = None
        self._wt1_values: deque[float] = deque(maxlen=int(config.wave_trend_sma_length))
        self._previous_wt: tuple[float, float] | None = None
        self._rsi = WilderRsi(int(config.rsi_length))
        self._fib_low: float | None = None
        self._fib_high: float | None = None
        self._exit_side: OrderSide | None = None
        self._take_profit_price: float | None = None
        self._stop_loss_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._advance(bar=bar, trade=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_position() or self._has_pending_order():
            return
        self._enter(side, price)

    def _advance(self, *, bar: Bar, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if trade:
            in_position = self._has_position()
            if (
                self._exit_pending
                or (in_position and self._stop_loss_hit(high=high, low=low))
                or self._exit_was_touched(high=high, low=low)
            ):
                self._clear_exit()
                if self._latch_exit(in_position):
                    return
            if self._has_pending_order():
                return

        average_price = (high + low + close) / 3.0
        self._esa = ema_next(self._esa, average_price, int(self.config.channel_length))
        absolute_deviation = abs(average_price - self._esa)
        self._deviation = ema_next(
            self._deviation,
            absolute_deviation,
            int(self.config.channel_length),
        )
        channel_index = wave_trend_ci(
            average_price=average_price,
            esa=self._esa,
            deviation=self._deviation,
        )
        self._wt1 = ema_next(self._wt1, channel_index, int(self.config.average_length))
        self._wt1_values.append(self._wt1)
        rsi = self._rsi.update(close)

        self._fib_low = low if self._fib_low is None else min(self._fib_low, low)
        self._fib_high = high if self._fib_high is None else max(self._fib_high, high)

        if len(self._wt1_values) < int(self.config.wave_trend_sma_length):
            return
        wt2 = sum(self._wt1_values) / len(self._wt1_values)
        current_wt = (self._wt1, wt2)
        previous_wt = self._previous_wt
        self._previous_wt = current_wt
        if rsi is None or previous_wt is None:
            return

        levels = fibonacci_levels(self._fib_low, self._fib_high)
        buy, sell = entry_signals(
            rsi=rsi,
            close=close,
            fib_levels=levels,
            cross_up=crossed_over(previous_wt[0], previous_wt[1], current_wt[0], current_wt[1]),
            cross_down=crossed_under(previous_wt[0], previous_wt[1], current_wt[0], current_wt[1]),
            rsi_oversold=float(self.config.rsi_oversold),
            rsi_overbought=float(self.config.rsi_overbought),
        )

        if trade and buy and not self.portfolio.is_net_long(self.config.instrument_id):
            self._open(OrderSide.BUY, close)
        elif trade and sell and not self.portfolio.is_net_short(self.config.instrument_id):
            self._open(OrderSide.SELL, close)
        elif trade and self._has_position():
            self._refresh_exit(close=close)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._has_position():
            # Close the opposite position first; open only once actually flat.
            self._clear_exit()
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _enter(self, side: OrderSide, close: float) -> bool:
        quantity = self._quantity(close)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_exit(side=side, close=close)
        return True

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_order():
            return True
        self._exit_pending = False
        return False

    def _stop_loss_hit(self, *, high: float, low: float) -> bool:
        """Percent loss exit from the actual average entry price (scaled by 100)."""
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
        if self.portfolio.is_net_long(self.config.instrument_id):
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _set_exit(self, *, side: OrderSide, close: float) -> None:
        self._exit_side = side
        self._refresh_exit(close=close)

    def _refresh_exit(self, *, close: float) -> None:
        if self.instrument is None or self._exit_side is None:
            return
        pip_value = self.instrument.price_increment.as_double() * float(self.config.pip_ticks)
        is_long = self._exit_side == OrderSide.BUY
        take_profit_pips = (
            float(self.config.long_take_profit_pips)
            if is_long
            else float(self.config.short_take_profit_pips)
        )
        stop_loss_pips = (
            float(self.config.long_stop_loss_pips)
            if is_long
            else float(self.config.short_stop_loss_pips)
        )
        self._take_profit_price, self._stop_loss_price = bracket_prices(
            close=close,
            pip_value=pip_value,
            take_profit_pips=take_profit_pips,
            stop_loss_pips=stop_loss_pips,
            is_long=is_long,
        )

    def _exit_was_touched(self, *, high: float, low: float) -> bool:
        if self._take_profit_price is None or self._stop_loss_price is None:
            return False
        if self._exit_side == OrderSide.BUY and self.portfolio.is_net_long(self.config.instrument_id):
            return high >= self._take_profit_price or low <= self._stop_loss_price
        if self._exit_side == OrderSide.SELL and self.portfolio.is_net_short(self.config.instrument_id):
            return low <= self._take_profit_price or high >= self._stop_loss_price
        return False

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )

    def _has_pending_order(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_exit(self) -> None:
        self._exit_side = None
        self._take_profit_price = None
        self._stop_loss_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._esa = None
        self._deviation = None
        self._wt1 = None
        self._wt1_values.clear()
        self._previous_wt = None
        self._rsi.reset()
        self._fib_low = None
        self._fib_high = None
        self._clear_exit()
        self._exit_pending = False
        self._deferred_entry = None

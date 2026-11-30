from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hma-ema-shift-rsi-dual-stoch-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        return sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(sqrt(period)))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


def _pine_stoch(
    closes: deque[float],
    highs: deque[float],
    lows: deque[float],
    length: int,
) -> float | None:
    if len(closes) < length or len(highs) < length or len(lows) < length:
        return None
    c = list(closes)[-length:]
    h = list(highs)[-length:]
    lo = list(lows)[-length:]
    highest = max(h)
    lowest = min(lo)
    if highest == lowest:
        return 50.0
    return 100.0 * (c[-1] - lowest) / (highest - lowest)


class HmaEmaShiftRsiDualStochBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_length: PositiveInt = 12
    ema_length: PositiveInt = 5
    ema_shift: PositiveInt = 2
    rsi_length: PositiveInt = 14
    stoch1_length: PositiveInt = 12
    stoch2_length: PositiveInt = 5
    stoch_smooth: PositiveInt = 3
    profit_factor: PositiveFloat = 1.65
    stop_lookback: PositiveInt = 2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HmaEmaShiftRsiDualStochBracket(Strategy):
    """HMA vs shifted EMA cross with RSI and dual stochastic filters.

    FMZ index 3902 (Multi-Indicator-Crossover-Momentum-Trend-Following-Strategy-Quantitative-Trading-System-Combining-Hull-with-EMA-RSI-and-Dual-Stochastic-Oscillators.md).
    Long when price above HMA and shifted EMA, RSI and both stoch %K above 50, and
    ``crossover(hma, emaShifted)``; short mirrored. Stop at prior 2-bar extreme;
    take-profit at 1.65x stop distance. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side (arming its brackets) only once
    ``on_position_closed`` proves the account flat with no pending orders. The
    existing prior-extreme stop and 1.65R target fixed at entry are kept as the loss
    exit; a hit cancels orders and latches reduce-only closes until actually flat,
    with no entry on that path. The structural stop cannot be derived from the
    average fill, so a position found after a restart without recorded brackets is
    closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart close.
    """

    def __init__(self, config: HmaEmaShiftRsiDualStochBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        cap = max(int(config.hma_length) * 4, int(config.rsi_length) + 20)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = _HmaStream(int(config.hma_length))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._ema_hist: deque[float] = deque(maxlen=int(config.ema_shift) + 4)
        self._k1_hist: deque[float] = deque(maxlen=int(config.stoch_smooth) + 2)
        self._k2_hist: deque[float] = deque(maxlen=int(config.stoch_smooth) + 2)
        self._prev_lows: deque[float] = deque(maxlen=int(config.stop_lookback) + 1)
        self._prev_highs: deque[float] = deque(maxlen=int(config.stop_lookback) + 1)
        self._prev_hma: float | None = None
        self._prev_ema_shifted: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_price <= 0.0:
            # Restart without recorded brackets: the prior-extreme stop is not derivable
            # from the average fill, so close through the exit latch instead of holding.
            self._exit_pending = True
        hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig, long_stop, short_stop = signals
        if long_sig and not is_long:
            side, stop = OrderSide.BUY, long_stop
        elif short_sig and not is_short:
            side, stop = OrderSide.SELL, short_stop
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, stop)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*deferred)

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[bool, bool, float, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_hma = self._prev_hma
        prev_ema_shifted = self._prev_ema_shifted

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        if self._ema.initialized:
            self._ema_hist.append(float(self._ema.value))

        hma = self._hma.update(close)
        shift = int(self.config.ema_shift)
        ema_shifted = self._ema_hist[-(shift + 1)] if len(self._ema_hist) > shift else None
        k1 = _pine_stoch(self._closes, self._highs, self._lows, int(self.config.stoch1_length))
        k2 = _pine_stoch(self._closes, self._highs, self._lows, int(self.config.stoch2_length))
        if k1 is not None:
            self._k1_hist.append(k1)
        if k2 is not None:
            self._k2_hist.append(k2)
        smooth = int(self.config.stoch_smooth)
        k1_smooth = (
            sum(list(self._k1_hist)[-smooth:]) / smooth if len(self._k1_hist) >= smooth else None
        )
        k2_smooth = (
            sum(list(self._k2_hist)[-smooth:]) / smooth if len(self._k2_hist) >= smooth else None
        )

        long_stop = (
            min(list(self._prev_lows)[-int(self.config.stop_lookback) :])
            if len(self._prev_lows) >= int(self.config.stop_lookback)
            else low
        )
        short_stop = (
            max(list(self._prev_highs)[-int(self.config.stop_lookback) :])
            if len(self._prev_highs) >= int(self.config.stop_lookback)
            else high
        )
        self._prev_lows.append(low)
        self._prev_highs.append(high)

        if (
            hma is None
            or ema_shifted is None
            or not self._rsi.initialized
            or k1_smooth is None
            or k2_smooth is None
        ):
            if hma is not None and ema_shifted is not None:
                self._prev_hma = hma
                self._prev_ema_shifted = ema_shifted
            return None

        rsi = float(self._rsi.value) * 100.0
        long_sig = short_sig = False
        if trade and prev_hma is not None and prev_ema_shifted is not None:
            cross_up = _crossed_over(prev_hma, prev_ema_shifted, hma, ema_shifted)
            cross_down = _crossed_under(prev_hma, prev_ema_shifted, hma, ema_shifted)
            long_sig = (
                close > hma
                and close > ema_shifted
                and rsi > 50.0
                and k1_smooth > 50.0
                and k2_smooth > 50.0
                and cross_up
            )
            short_sig = (
                close < hma
                and close < ema_shifted
                and rsi < 50.0
                and k1_smooth < 50.0
                and k2_smooth < 50.0
                and cross_down
            )
        self._prev_hma = hma
        self._prev_ema_shifted = ema_shifted
        if not trade:
            return False, False, long_stop, short_stop
        return long_sig, short_sig, long_stop, short_stop

    def _set_brackets(self, *, entry: float, stop: float, long: bool) -> None:
        pf = float(self.config.profit_factor)
        if long:
            self._stop_price = stop
            self._take_profit_price = entry + (entry - stop) * pf
        else:
            self._stop_price = stop
            self._take_profit_price = entry - (stop - entry) * pf

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._set_brackets(entry=price, stop=stop, long=side == OrderSide.BUY)

    def _qty(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma = _HmaStream(int(self.config.hma_length))
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._ema_hist.clear()
        self._k1_hist.clear()
        self._k2_hist.clear()
        self._prev_lows.clear()
        self._prev_highs.clear()
        self._ema.reset()
        self._rsi.reset()
        self._prev_hma = None
        self._prev_ema_shifted = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

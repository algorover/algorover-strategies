from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self.value = None


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


STRATEGY_SLUG = "donchian-momentum-tsl-long"


class DonchianMomentumTslLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_entry_length: PositiveInt = 40
    short_high_low_period: PositiveInt = 120
    long_high_low_period: PositiveInt = 180
    consider_new_high_lows: bool = True
    consider_ma_alignment: bool = True
    ma_lookback: PositiveInt = 40
    atr_length: PositiveInt = 22
    atr_mult: PositiveFloat = 4.0
    yearly_lookback: PositiveInt = 8760
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DonchianMomentumTslLong(Strategy):
    """Donchian breakout long with MA-stack and ATR trailing stop.

    FMZ index 3073 (基于动能突破策略The-momentum-breakout-strategy.md).
    Executable Pine: long on ``crossover(close, eUpper[1])`` with new-high, yearly-high, and
    EMA-stack filters; default exit ``tsl = max(close - atrMult*atr, tsl[1])`` while long.
    Source has ``shortCondition`` but no short ``strategy.entry`` — long-only port. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``request.security`` yearly highs approximated
    with rolling ``yearly_lookback`` bar window. Managed ``order_fraction`` replaces 100% equity.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one long position at a time. The existing ATR trailing stop
    is the loss exit: a completed bar whose low reaches it cancels open orders and closes
    reduce-only through a latch that holds (no entries) until actually flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and trailing-stop exit latch.

    Changelog 2026-08-13: Donchian upper includes current bar; crossover uses ``eUpper[t-1]``
    and ``eUpper[t-2]`` separately per Pine ``crossover(close, eUpper[1])``.
    """

    def __init__(self, config: DonchianMomentumTslLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.short_high_low_period > config.long_high_low_period:
            raise ValueError("short_high_low_period must be <= long_high_low_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        entry_len = int(config.donchian_entry_length)
        self._highs: deque[float] = deque(maxlen=entry_len + 1)
        self._lows: deque[float] = deque(maxlen=entry_len + 1)
        self._closes: deque[float] = deque(maxlen=int(config.long_high_low_period))
        self._yearly_highs: deque[float] = deque(maxlen=int(config.yearly_lookback))
        self._yearly_lows: deque[float] = deque(maxlen=int(config.yearly_lookback))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._ema5 = PineEma(5)
        self._ema10 = PineEma(10)
        self._ema20 = PineEma(20)
        self._ema30 = PineEma(30)
        self._ema50 = PineEma(50)
        self._ema100 = PineEma(100)
        self._ema200 = PineEma(200)
        self._ma_alignment_hist: deque[int] = deque(maxlen=int(config.ma_lookback))
        self._prev_close: float | None = None
        self._prev_entry_upper: float | None = None
        self._prev_prev_entry_upper: float | None = None
        self._trail_stop: float | None = None
        self._exit_pending = False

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
            self._update(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._trail_stop is not None and low <= self._trail_stop

        long_sig = self._update(bar, trade=True)
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._trail_stop = None
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)
            if self._atr.initialized:
                self._trail_stop = close - float(self.config.atr_mult) * float(self._atr.value)
        elif is_long and self._atr.initialized:
            candidate = close - float(self.config.atr_mult) * float(self._atr.value)
            if self._trail_stop is None:
                self._trail_stop = candidate
            else:
                self._trail_stop = max(candidate, self._trail_stop)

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

    def _update(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_entry_upper
        prev_prev_upper = self._prev_prev_entry_upper

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._yearly_highs.append(high)
        self._yearly_lows.append(low)
        self._atr.handle_bar(bar)
        for ema in (
            self._ema5,
            self._ema10,
            self._ema20,
            self._ema30,
            self._ema50,
            self._ema100,
            self._ema200,
        ):
            ema.update(close)
        alignment = self._ma_alignment(close)
        self._ma_alignment_hist.append(alignment)

        entry_upper = None
        if len(self._highs) >= int(self.config.donchian_entry_length):
            entry_upper = max(list(self._highs)[-int(self.config.donchian_entry_length) :])

        long_sig = False
        if (
            trade
            and prev_close is not None
            and prev_upper is not None
            and prev_prev_upper is not None
            and prev_close <= prev_prev_upper
            and close > prev_upper
            and self._yearly_high_condition(close)
            and self._new_high_condition()
            and self._ma_alignment_long_condition()
        ):
            long_sig = True

        if entry_upper is not None:
            self._prev_prev_entry_upper = self._prev_entry_upper
            self._prev_entry_upper = entry_upper
        self._prev_close = close
        return long_sig

    def _ma_alignment(self, close: float) -> int:
        if not all(
            ema.initialized
            for ema in (
                self._ema5,
                self._ema10,
                self._ema20,
                self._ema30,
                self._ema50,
                self._ema100,
                self._ema200,
            )
        ):
            return 0
        e5 = float(self._ema5.value)
        e10 = float(self._ema10.value)
        e20 = float(self._ema20.value)
        e30 = float(self._ema30.value)
        e50 = float(self._ema50.value)
        e100 = float(self._ema100.value)
        e200 = float(self._ema200.value)
        if (
            close > e5 > e10 > e20 > e30 > e50 > e100 > e200
        ):
            return 1
        if close < e5 < e10 < e20 < e30 < e50 < e100 < e200:
            return -1
        return 0

    def _ma_alignment_long_condition(self) -> bool:
        if not self.config.consider_ma_alignment:
            return True
        if not self._ma_alignment_hist:
            return False
        return max(self._ma_alignment_hist) == 1

    def _new_high_condition(self) -> bool:
        if not self.config.consider_new_high_lows:
            return True
        short_len = int(self.config.short_high_low_period)
        long_len = int(self.config.long_high_low_period)
        if len(self._closes) < long_len:
            return False
        closes = list(self._closes)
        return max(closes[-short_len:]) == max(closes[-long_len:])

    def _yearly_high_condition(self, close: float) -> bool:
        if len(self._yearly_highs) < 2:
            return True
        yhigh = max(self._yearly_highs)
        prev = list(self._yearly_highs)[-2]
        if close > yhigh:
            return True
        return yhigh > prev

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._yearly_highs.clear()
        self._yearly_lows.clear()
        self._atr.reset()
        for ema in (
            self._ema5,
            self._ema10,
            self._ema20,
            self._ema30,
            self._ema50,
            self._ema100,
            self._ema200,
        ):
            ema.reset()
        self._ma_alignment_hist.clear()
        self._prev_close = None
        self._prev_entry_upper = None
        self._prev_prev_entry_upper = None
        self._trail_stop = None

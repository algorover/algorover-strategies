from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(
            high - low,
            abs(high - self._prev_close),
            abs(low - self._prev_close),
        )
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + tr) / self.period
        return self.value


def _pivot_high_significant(
    highs: list[float],
    atr: float,
    atr_mult: float,
    left: int,
    right: int,
) -> float | None:
    candidate = highs[right]
    threshold = atr * atr_mult
    for index in range(1, left + 1):
        if candidate < highs[right + index] + threshold:
            return None
    for index in range(right):
        if candidate < highs[index] + threshold:
            return None
    return candidate


def _pivot_low_significant(
    lows: list[float],
    atr: float,
    atr_mult: float,
    left: int,
    right: int,
) -> float | None:
    candidate = lows[right]
    threshold = atr * atr_mult
    for index in range(1, left + 1):
        if candidate > lows[right + index] - threshold:
            return None
    for index in range(right):
        if candidate > lows[index] - threshold:
            return None
    return candidate


class AtrFilterPivotStopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 4
    right_bars: PositiveInt = 2
    atr_length: PositiveInt = 14
    atr_mult: PositiveFloat = 0.1
    warmup_days: PositiveInt = 30


class AtrFilterPivotStopFlip(Strategy):
    """ATR-filtered pivot stop breakout entries.

    FMZ index 5554 (重要支点反转策略Significant-Pivot-Points-Reversal-Strategy.md).
    Confirmed pivot highs enable a buy stop at ``hprice + tick``; pivot lows enable a
    sell stop at ``lprice - tick``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21 review: evaluate stop touch before canceling armed pivots so
    the breakout bar still enters when ``high >= hprice + tick``.
    """

    def __init__(self, config: AtrFilterPivotStopFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _WilderAtr(int(config.atr_length))
        window = int(config.left_bars) + int(config.right_bars) + 1
        self._highs: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
        self._hprice = 0.0
        self._lprice = 0.0
        self._long_enabled = False
        self._short_enabled = False
        self._price_increment = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._price_increment = self.instrument.price_increment.as_double()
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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_stop, short_stop = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if long_stop and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_stop and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr = self._atr.update(high, low, close)
        self._highs.appendleft(high)
        self._lows.appendleft(low)

        left = int(self.config.left_bars)
        right = int(self.config.right_bars)
        needed = left + right + 1
        if atr is None or len(self._highs) < needed:
            return None

        highs = list(self._highs)[:needed]
        lows = list(self._lows)[:needed]
        sig_high = _pivot_high_significant(
            highs,
            atr,
            float(self.config.atr_mult),
            left,
            right,
        )
        sig_low = _pivot_low_significant(
            lows,
            atr,
            float(self.config.atr_mult),
            left,
            right,
        )

        new_high_pivot = sig_high is not None
        new_low_pivot = sig_low is not None
        if new_high_pivot:
            self._hprice = sig_high
            self._long_enabled = True
        if new_low_pivot:
            self._lprice = sig_low
            self._short_enabled = True

        long_stop = False
        short_stop = False
        if trade:
            long_stop = (
                self._long_enabled
                and high >= self._hprice + self._price_increment
            )
            short_stop = (
                self._short_enabled
                and low <= self._lprice - self._price_increment
            )

        if (
            self._long_enabled
            and not new_high_pivot
            and high > self._hprice
        ):
            self._long_enabled = False
        if (
            self._short_enabled
            and not new_low_pivot
            and low < self._lprice
        ):
            self._short_enabled = False

        if not trade:
            return False, False
        return long_stop, short_stop

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        assert self.instrument is not None
        try:
            s = sizing_snapshot(self, price=price)
            d = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=s.current_equity, current_gross_exposure=s.current_gross_exposure, reserved_open_order_exposure=s.reserved_open_order_exposure, max_equivalent_leverage=self.config.max_equivalent_leverage)
            q = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda x: self.instrument.make_qty(x, round_down=True))
            validate_order_minimums(quantity=float(q), price=price, contract_multiplier=float(self.instrument.multiplier))
            return q
        except Exception:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._hprice = 0.0
        self._lprice = 0.0
        self._long_enabled = False
        self._short_enabled = False

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stoch_k(highs: deque[float], lows: deque[float], close: float, length: int) -> float:
    window_high = max(highs)
    window_low = min(lows)
    span = window_high - window_low
    if span == 0.0:
        return 50.0
    return 100.0 * (close - window_low) / span


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class BbStochAtrRrBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stoch_length: PositiveInt = 14
    stoch_oversold: PositiveFloat = 20.0
    stoch_overbought: PositiveFloat = 80.0
    atr_length: PositiveInt = 14
    atr_profit_mult: PositiveFloat = 3.0
    atr_loss_mult: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class BbStochAtrRrBracketFlip(Strategy):
    """BB reclaim cross with stochastic level filter and ATR risk-reward brackets.

    FMZ index 5764 (高频混合技术分析量化策略-High-Frequency-Hybrid-Technical-Analysis-Quantitative-Strategy.md).
    Long on ``crossover(close, lowerBB)`` with ``ta.stoch(...) < 20``; short on
    ``crossunder(close, upperBB)`` with stoch ``> 80``. Brackets at ``1×ATR`` stop and
    ``3×ATR`` take-profit from entry. Source ``period: 15m`` →
    ``15-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbStochAtrRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        stoch_len = int(config.stoch_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._highs: deque[float] = deque(maxlen=stoch_len)
        self._lows: deque[float] = deque(maxlen=stoch_len)
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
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
        long_sig, short_sig = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._stop_price > 0.0:
            if low <= self._stop_price or high >= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                is_long = False
        elif is_short and self._stop_price > 0.0:
            if high >= self._stop_price or low <= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                is_short = False

        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._set_brackets(close, long=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._set_brackets(close, long=False)
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)
        basis = sum(window) / bb_len
        dev = float(self.config.bb_mult) * sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        atr_val = self._atr.update(high, low, close)
        bands = self._bands()
        long_sig = short_sig = False

        if (
            trade
            and bands is not None
            and atr_val is not None
            and len(self._highs) >= int(self.config.stoch_length)
            and self._prev_close is not None
            and self._prev_lower is not None
            and self._prev_upper is not None
        ):
            _, upper, lower = bands
            stoch_k = _pine_stoch_k(self._highs, self._lows, close, int(self.config.stoch_length))
            long_sig = (
                _crossed_over(self._prev_close, self._prev_lower, close, lower)
                and stoch_k < float(self.config.stoch_oversold)
            )
            short_sig = (
                _crossed_under(self._prev_close, self._prev_upper, close, upper)
                and stoch_k > float(self.config.stoch_overbought)
            )

        if bands is not None:
            _, upper, lower = bands
            self._prev_lower = lower
            self._prev_upper = upper
        self._prev_close = close
        return long_sig, short_sig

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        atr_val = float(self._atr.value or 0.0)
        loss = atr_val * float(self.config.atr_loss_mult)
        profit = atr_val * float(self.config.atr_profit_mult)
        if long:
            self._stop_price = entry - loss
            self._take_profit_price = entry + profit
        else:
            self._stop_price = entry + loss
            self._take_profit_price = entry - profit

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-stoch-atr-rr-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stoch-atr-rr-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._clear_bracket()

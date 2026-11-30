from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "parallel-bar-atr-trail-rr-bracket"


@dataclass(frozen=True)
class _Ohlc:
    open: float
    high: float
    low: float
    close: float


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


def _is_big_red(candle: _Ohlc, range_sma: float) -> bool:
    span = candle.high - candle.low
    if span <= 0.0:
        return False
    body = (candle.open - candle.close) / span
    return body > 0.8 and span > range_sma


def _is_big_green(candle: _Ohlc, range_sma: float) -> bool:
    span = candle.high - candle.low
    if span <= 0.0:
        return False
    body = (candle.close - candle.open) / span
    return body > 0.8 and span > range_sma


class ParallelBarAtrTrailRrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bar_lookback: PositiveInt = 10
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.0
    risk_reward: PositiveFloat = 3.0
    range_sma_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    rsi_exit_enabled: bool = True
    rsi_upper: PositiveFloat = 75.0
    rsi_lower: PositiveFloat = 25.0
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ParallelBarAtrTrailRrBracket(Strategy):
    """Parallel bar reversal with ATR trailing stop and fixed risk-reward target.

    FMZ index 5720 (Advanced-Dynamic-Trailing-Stop-with-Risk-Reward-Targeting-Strategy.md).
    Long on prior big-red then current big-green parallel pattern; Pine default side
    is Long only. Trailing stop ratchets from ``lowest(low,N) - ATR×mult``; take-profit
    at entry + ``risk_reward × R``. Optional RSI extreme exit on ``rsi(high/low)``.
    Pine fixed-dollar sizing replaced with ``notional_fraction``. Source ``period: 2h``
    → ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). Entries open only when flat with nothing pending, and trade
    state (trailing stop, take-profit, risk) is seeded only for a submitted entry. The
    ratcheting ATR trailing stop is the loss exit; stop, take-profit and RSI exits latch
    reduce-only closes until flat with nothing pending. After a restart without trade state
    the entry risk is unknown, so the position is closed; a net position without a strategy
    position record is also closed.
    """

    def __init__(self, config: ParallelBarAtrTrailRrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _WilderAtr(int(config.atr_length))
        self._rsi_high = _WilderRsi(int(config.rsi_length))
        self._rsi_low = _WilderRsi(int(config.rsi_length))
        lookback = int(config.bar_lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._ranges: deque[float] = deque(maxlen=int(config.range_sma_length))
        self._bars: deque[_Ohlc] = deque(maxlen=3)
        self._trailing_stop = 0.0
        self._take_profit = 0.0
        self._entry_price = 0.0
        self._risk_r = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        long_entry, short_entry = self._advance(bar, trade=True)
        atr_val = self._atr.value

        exit_hit = (
            in_position
            and not self._exit_pending
            and self._exit_hit(high, low, is_long=is_long, atr_val=atr_val)
        )
        if self._exit_pending or exit_hit:
            self._clear_trade_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or atr_val is None:
            return

        close = bar.close.as_double()
        if long_entry and self.config.allow_long and not is_long and not is_short:
            long_stop = min(self._lows) - float(self.config.atr_multiplier) * atr_val
            risk = close - long_stop
            if risk > 0.0 and self._enter(OrderSide.BUY, close):
                self._entry_price = close
                self._risk_r = risk
                self._trailing_stop = long_stop
                self._take_profit = close + float(self.config.risk_reward) * risk
        elif short_entry and self.config.allow_short and not is_long and not is_short:
            short_stop = max(self._highs) + float(self.config.atr_multiplier) * atr_val
            risk = short_stop - close
            if risk > 0.0 and self._enter(OrderSide.SELL, close):
                self._entry_price = close
                self._risk_r = risk
                self._trailing_stop = short_stop
                self._take_profit = close - float(self.config.risk_reward) * risk

    def _exit_hit(self, high: float, low: float, *, is_long: bool, atr_val: float | None) -> bool:
        """Ratchet the trailing stop, then report stop, take-profit, RSI or unprotected exits."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._trailing_stop <= 0.0:
            # Restart without trade state: the entry risk is unknown, so close.
            return True
        if is_long:
            if atr_val is not None:
                long_stop = min(self._lows) - float(self.config.atr_multiplier) * atr_val
                if long_stop > self._trailing_stop:
                    self._trailing_stop = long_stop
            rsi_exit = (
                self.config.rsi_exit_enabled
                and self._rsi_high.initialized
                and self._rsi_high.value > float(self.config.rsi_upper)
            )
            return low <= self._trailing_stop or high >= self._take_profit or rsi_exit
        if atr_val is not None:
            short_stop = max(self._highs) + float(self.config.atr_multiplier) * atr_val
            if short_stop < self._trailing_stop:
                self._trailing_stop = short_stop
        rsi_exit = (
            self.config.rsi_exit_enabled
            and self._rsi_low.initialized
            and self._rsi_low.value < float(self.config.rsi_lower)
        )
        return high >= self._trailing_stop or low <= self._take_profit or rsi_exit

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        span = high - low
        self._lows.append(low)
        self._highs.append(high)
        self._ranges.append(span)
        self._atr.update(high, low, close)
        self._rsi_high.update(high)
        self._rsi_low.update(low)
        self._bars.append(_Ohlc(open_, high, low, close))

        if (
            self._atr.value is None
            or len(self._bars) < 2
            or len(self._ranges) < int(self.config.range_sma_length)
            or len(self._lows) < int(self.config.bar_lookback)
        ):
            return False, False

        range_sma = sum(self._ranges) / len(self._ranges)
        prev = self._bars[-2]
        curr = self._bars[-1]
        parallel = _is_big_red(prev, range_sma) and _is_big_green(curr, range_sma)
        if not trade:
            return False, False
        return parallel and self.config.allow_long, parallel and self.config.allow_short

    def _clear_trade_state(self) -> None:
        self._trailing_stop = 0.0
        self._take_profit = 0.0
        self._entry_price = 0.0
        self._risk_r = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._lows.clear()
        self._highs.clear()
        self._ranges.clear()
        self._bars.clear()
        self._clear_trade_state()
        self._exit_pending = False

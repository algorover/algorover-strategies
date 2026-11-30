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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-rsi-bb-or-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class MacdRsiBbOrAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 3.0
    take_atr_mult: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MacdRsiBbOrAtrBracketFlip(Strategy):
    """OR-combined MACD/RSI/BB entries with ATR brackets and signal exits.

    FMZ index 4235 (Multi-Technical-Indicator-Dynamic-Adaptive-Trading-Strategy-MTDAT.md).
  Flat-only entries when MACD crosses, RSI extreme, or price outside BB; ATR 3× stop
  and 5× take at entry; opposite OR bundle closes open position. Pine spread omitted.
  Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.
  Review 2026-08-18: new entries only when flat at bar open (Pine ``opentrades==0``).

    Managed runtime contract: one position, entries only when flat at bar open with no
    pending orders; openings go only through the shared capital-fraction decision with
    the Runtime exposure snapshot (replaces balance-based sizing). ATR brackets are set
    at entry; after a restart (no recorded levels) they are rebuilt from the cached
    position's actual average entry and the current ATR, and a net position without a
    strategy position record is closed. Bracket and opposite-signal exits latch: cancel
    open orders, keep closing reduce-only until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart-safe brackets and
    exit latch.
    """

    def __init__(self, config: MacdRsiBbOrAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.01:
            raise ValueError("stop_atr_mult must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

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
        was_flat = not in_position

        exit_now = in_position and (
            not self._ensure_brackets(long=is_long)
            or self._bracket_hit(long=is_long, high=high, low=low)
        )

        state = self._advance(bar, trade=True)
        if not exit_now and in_position and state is not None and not self._has_pending():
            buy_sig, sell_sig = state
            exit_now = (is_long and sell_sig) or (is_short and buy_sig)
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
        if state is None or self._has_pending():
            return
        buy_sig, sell_sig = state
        close = bar.close.as_double()
        atr_val = self._atr.value

        if atr_val is None or not was_flat:
            return
        if buy_sig:
            if self._enter(OrderSide.BUY, close):
                self._set_brackets(close, atr_val, long=True)
        elif sell_sig:
            if self._enter(OrderSide.SELL, close):
                self._set_brackets(close, atr_val, long=False)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._bb_basis.update_raw(close)
        self._closes.append(close)
        atr_val = self._atr.update(high, low, close)

        if not (
            self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
            and self._bb_basis.initialized
            and atr_val is not None
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        if stdev is None:
            return None
        basis = float(self._bb_basis.value)
        dev = float(self.config.bb_mult) * stdev
        upper = basis + dev
        lower = basis - dev
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value)

        macd_buy = _crossed_over(self._prev_macd, self._prev_signal, macd_line, signal_line)
        macd_sell = _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line)
        self._prev_macd = macd_line
        self._prev_signal = signal_line

        if not trade:
            return False, False

        buy_sig = (
            macd_buy
            or rsi_val < float(self.config.rsi_oversold)
            or close < lower
        )
        sell_sig = (
            macd_sell
            or rsi_val > float(self.config.rsi_overbought)
            or close > upper
        )
        return buy_sig, sell_sig

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        sl = float(self.config.stop_atr_mult) * atr_val
        tp = float(self.config.take_atr_mult) * atr_val
        if long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp

    def _ensure_brackets(self, *, long: bool) -> bool:
        """Rebuild missing bracket levels from the actual average entry (restart-safe).

        Returns False when the open position cannot be protected (no strategy position
        record, no usable average entry or no ATR yet), so the caller closes it.
        """
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        atr_val = self._atr.value
        if entry <= 0.0 or atr_val is None:
            return False
        self._set_brackets(entry, atr_val, long=long)
        return self._stop_price > 0.0

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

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
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._bb_basis.reset()
        self._closes.clear()
        self._atr.reset()
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

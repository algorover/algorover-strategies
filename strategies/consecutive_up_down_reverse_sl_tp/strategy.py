from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class _PineAtr:
    """Calculate Pine v4 ATR with an RMA of true range."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + true_range) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


def _next_counts(previous_close: float | None, close: float, ups: int, downs: int) -> tuple[int, int]:
    """Return the next consecutive up and down close counts."""
    if previous_close is None:
        return 0, 0
    if close > previous_close:
        return ups + 1, 0
    if close < previous_close:
        return 0, downs + 1
    return 0, 0


def _directed_signals(
    buy_signal: bool,
    sell_signal: bool,
    *,
    reverse_trades: bool,
    direction: int,
) -> tuple[bool, bool]:
    """Map raw signals to permitted long and short entry signals."""
    long_signal = sell_signal if reverse_trades else buy_signal
    short_signal = buy_signal if reverse_trades else sell_signal
    return long_signal and direction >= 0, short_signal and direction <= 0


class ConsecutiveUpDownReverseSlTpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    direction: int = 0
    consecutive_bars_up: PositiveInt = 3
    consecutive_bars_down: PositiveInt = 4
    use_stop_loss_take_profit: bool = True
    stop_type: str = "ATR Stop"
    swing_lookback: PositiveInt = 10
    swing_increment_pct: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 5.0
    take_profit_rrr: PositiveFloat = 5.0
    trailing_stop: bool = True
    allow_direct_reverse: bool = True
    reverse_trades: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 42


class ConsecutiveUpDownReverseSlTp(Strategy):
    """Trade consecutive daily closes with optional reversal and SL/TP exits.

    FMZ 438026 uses daily bars. Raw buy and sell signals require three rising
    closes and four falling closes after bar index 40. The default ATR stop is
    captured when an entry is submitted, and the take-profit distance is five
    times the initial stop risk. Direct reversal is enabled by default.
    """

    _STOP_TYPES = {"Strategy Stop", "Swing Lo/Hi", "ATR Stop"}

    def __init__(self, config: ConsecutiveUpDownReverseSlTpConfig) -> None:
        super().__init__(config)
        if config.direction not in {-1, 0, 1}:
            raise ValueError("direction must be -1, 0, or 1")
        if config.stop_type not in self._STOP_TYPES:
            raise ValueError("stop_type must be Strategy Stop, Swing Lo/Hi, or ATR Stop")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _PineAtr(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._previous_close: float | None = None
        self._ups = 0
        self._downs = 0
        self._bar_index = -1
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._entry_reference_high = 0.0
        self._entry_reference_low = 0.0
        self._pending_target = 0
        self._blocked_signal = 0
        self._closing_for_reversal = False
        self._protective_closing = False
        self._protective_close_sent = False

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._protective_closing:
            self._drive_protective_close()
            return
        if self._exit_triggered(bar, is_long=is_long, is_short=is_short):
            self._pending_target = 0
            self._protective_closing = True
            self._protective_close_sent = False
            self._drive_protective_close()
            self._clear_exit_levels()
            return
        if self.config.allow_direct_reverse:
            if (state["requested_long"] and self.config.direction < 0 and is_short) or (
                state["requested_short"] and self.config.direction > 0 and is_long
            ):
                self._pending_target = 0
                self._protective_closing = True
                self._protective_close_sent = False
                self._drive_protective_close()
                self._clear_exit_levels()
                return
        desired = 1 if state["long_signal"] else -1 if state["short_signal"] else 0
        if desired == 0:
            self._blocked_signal = 0
        elif desired != self._blocked_signal and (self.config.allow_direct_reverse or not (is_long or is_short)):
            self._pending_target = desired
            self._blocked_signal = 0
        if self._pending_target:
            self._rebalance(self._pending_target, bar, state["atr"])

    def _drive_protective_close(self) -> None:
        """保护退出先撤增仓单，只发一次平仓并等真实仓位归零。"""
        trade_id = self.config.instrument_id
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            if not self._protective_close_sent and not pending:
                self.close_all_positions(trade_id, reduce_only=True)
                self._protective_close_sent = True
            return
        if pending:
            return
        self._protective_closing = False
        self._protective_close_sent = False

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, bar: Bar, atr: float | None) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if (order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)) and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._closing_for_reversal:
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._closing_for_reversal = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            if not self._closing_for_reversal:
                self._closing_for_reversal = True
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exit_levels()
            return
        self._closing_for_reversal = False
        self._pending_target = 0
        if not self._enter(side, bar, atr):
            self._blocked_signal = desired
            return
        self._blocked_signal = desired

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr = self._atr.update(high, low, close)
        self._highs.append(high)
        self._lows.append(low)
        self._bar_index += 1
        self._ups, self._downs = _next_counts(
            self._previous_close,
            close,
            self._ups,
            self._downs,
        )
        self._previous_close = close
        buy_signal = self._ups >= int(self.config.consecutive_bars_up) and self._bar_index > 40
        sell_signal = self._downs >= int(self.config.consecutive_bars_down) and self._bar_index > 40
        requested_long = sell_signal if self.config.reverse_trades else buy_signal
        requested_short = buy_signal if self.config.reverse_trades else sell_signal
        long_signal, short_signal = _directed_signals(
            buy_signal,
            sell_signal,
            reverse_trades=self.config.reverse_trades,
            direction=self.config.direction,
        )
        if not trade:
            return None
        return {
            "long_signal": long_signal,
            "short_signal": short_signal,
            "requested_long": requested_long,
            "requested_short": requested_short,
            "atr": atr,
        }

    def _entry_stop(self, side: OrderSide, bar: Bar, atr: float | None) -> float | None:
        if self.config.stop_type == "Strategy Stop":
            return None
        if self.config.stop_type == "Swing Lo/Hi":
            increment = float(self.config.swing_increment_pct) * 0.01
            if side == OrderSide.BUY:
                return min(self._lows) * (1.0 - increment)
            return max(self._highs) * (1.0 + increment)
        if atr is None:
            return None
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        distance = atr * float(self.config.atr_multiple)
        return ohlc4 - distance if side == OrderSide.BUY else ohlc4 + distance

    def _enter(self, side: OrderSide, bar: Bar, atr: float | None) -> bool:
        close = bar.close.as_double()
        quantity = self._qty(close)
        if quantity is None:
            return False
        stop = self._entry_stop(side, bar, atr)
        self._stop_price = stop
        self._entry_reference_high = bar.high.as_double()
        self._entry_reference_low = bar.low.as_double()
        if stop is None:
            self._take_profit_price = None
        elif side == OrderSide.BUY:
            self._take_profit_price = close + (close - stop) * float(self.config.take_profit_rrr)
        else:
            self._take_profit_price = close - (stop - close) * float(self.config.take_profit_rrr)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

        return True

    def _exit_triggered(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if not self.config.use_stop_loss_take_profit or self._stop_price is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long and self.config.trailing_stop:
            initial_distance = self._entry_reference_high - self._stop_price
            candidate = high - initial_distance
            self._stop_price = max(self._stop_price, candidate)
        elif is_short and self.config.trailing_stop:
            initial_distance = self._stop_price - self._entry_reference_low
            candidate = low + initial_distance
            self._stop_price = min(self._stop_price, candidate)
        if is_long:
            return low <= self._stop_price or (
                self._take_profit_price is not None and high >= self._take_profit_price
            )
        if is_short:
            return high >= self._stop_price or (
                self._take_profit_price is not None and low <= self._take_profit_price
            )
        return False

    def _qty(self, price: float):
        """按 Runtime 当前权益、已成交及未成交开仓敞口裁剪订单。"""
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
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="consecutive-up-down-reverse-sl-tp", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-up-down-reverse-sl-tp", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_exit_levels(self) -> None:
        self._stop_price = None
        self._take_profit_price = None
        self._entry_reference_high = 0.0
        self._entry_reference_low = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._protective_close_sent = False
        self._pending_target = 0
        self._blocked_signal = 0
        self._closing_for_reversal = False
        self._protective_closing = False
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._ups = 0
        self._downs = 0
        self._bar_index = -1
        self._clear_exit_levels()

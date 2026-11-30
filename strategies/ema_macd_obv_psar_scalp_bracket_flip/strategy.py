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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-macd-obv-psar-scalp-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PinePsarTrend:
    """Pine v4 inline PSAR with ``uptrend`` flag from FMZ index 4007 source."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = False
        self.sar: float | None = None
        self._ep = 0.0
        self._af = start
        self._next_bar_sar = 0.0
        self._bar_index = 0
        self._prev_low = 0.0
        self._prev_high = 0.0
        self._prev_close = 0.0
        self._low1 = 0.0
        self._high1 = 0.0

    def update(self, high: float, low: float, close: float) -> None:
        if self._bar_index == 0:
            self._prev_low = low
            self._prev_high = high
            self._prev_close = close
            self._bar_index = 1
            return
        first_trend_bar = False
        self.sar = self._next_bar_sar
        if self._bar_index == 1:
            if close > self._prev_close:
                self.uptrend = True
                self._ep = high
                prev_sar = self._prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self._ep = low
                prev_sar = self._prev_high
                prev_ep = low
            first_trend_bar = True
            self.sar = prev_sar + self._start * (prev_ep - prev_sar)
        if self.uptrend:
            if self.sar > low:
                first_trend_bar = True
                self.uptrend = False
                self.sar = max(self._ep, high)
                self._ep = low
                self._af = self._start
        else:
            if self.sar < high:
                first_trend_bar = True
                self.uptrend = True
                self.sar = min(self._ep, low)
                self._ep = high
                self._af = self._start
        if not first_trend_bar:
            if self.uptrend:
                if high > self._ep:
                    self._ep = high
                    self._af = min(self._af + self._increment, self._maximum)
            elif low < self._ep:
                self._ep = low
                self._af = min(self._af + self._increment, self._maximum)
        if self.uptrend:
            self.sar = min(self.sar, self._prev_low)
            if self._bar_index > 1:
                self.sar = min(self.sar, self._low1)
        else:
            self.sar = max(self.sar, self._prev_high)
            if self._bar_index > 1:
                self.sar = max(self.sar, self._high1)
        self._next_bar_sar = self.sar + self._af * (self._ep - self.sar)
        self._low1 = self._prev_low
        self._high1 = self._prev_high
        self._prev_low = low
        self._prev_high = high
        self._prev_close = close
        self._bar_index += 1

    @property
    def initialized(self) -> bool:
        return self._bar_index > 2 and self.sar is not None


class EmaMacdObvPsarScalpBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    obv_short_length: PositiveInt = 1
    obv_long_length: PositiveInt = 8
    psar_start: PositiveFloat = 0.1
    psar_increment: PositiveFloat = 0.05
    psar_maximum: PositiveFloat = 0.3
    ema_length: PositiveInt = 200
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 25
    macd_signal_length: PositiveInt = 9
    max_entries: PositiveInt = 100
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class EmaMacdObvPsarScalpBracketFlip(Strategy):
    """EMA200 MACD histogram cross with OBV oscillator and PSAR brackets.

    FMZ index 4007 (多指标趋势追踪止盈止损策略Multi-indicator-Trend-Following-Strategy-with-Stop-Loss-and-Take-Profit.md).
    Long on MACD histogram cross up with close above EMA200, PSAR uptrend and negative OBV
    oscillator; short on histogram cross down with close below EMA200, PSAR downtrend and
    positive OBV oscillator.     Take-profit and stop set at entry ± PSAR distance; opposite signal
    also exits. Opposite-direction signals reset the other side's entry counter per Pine
    ``if(short) entrys:=0`` / ``if(long) entry:=0``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. An opposite
    signal closes reduce-only first and the new side opens only once flat with no
    working orders. A PSAR stop/take-profit hit cancels orders and latches
    reduce-only closes until actually flat; a position without recorded PSAR
    brackets (restart) is closed through the same latch because the entry PSAR
    distance cannot be derived from the fill.
    """

    def __init__(self, config: EmaMacdObvPsarScalpBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._pending_reversal: tuple[OrderSide, float, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vol_short = ExponentialMovingAverage(int(config.obv_short_length))
        self._vol_long = ExponentialMovingAverage(int(config.obv_long_length))
        self._psar = _PinePsarTrend(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
        )
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd_fast = SimpleMovingAverage(int(config.macd_fast_length))
        self._macd_slow = SimpleMovingAverage(int(config.macd_slow_length))
        self._macd_signal = SimpleMovingAverage(int(config.macd_signal_length))
        self._macd_line = 0.0
        self._prev_hist = 0.0
        self._prev_close = 0.0
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._long_open = False
        self._short_open = False
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0
        self._long_entry_count = 0
        self._short_entry_count = 0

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
        trade_id = self.config.instrument_id
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        unprotected = (is_long and not self._long_open) or (is_short and not self._short_open)
        if self._exit_pending or unprotected:
            self._clear_side_state()
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None:
            return
        long_sig, short_sig = signals

        if long_sig:
            self._short_entry_count = 0
        if short_sig:
            self._long_entry_count = 0

        if self._long_open and is_long:
            tp_hit = _crossed_over(prev_close, self._long_tp, close, self._long_tp) or (
                prev_high < self._long_tp <= high
            )
            sl_hit = _crossed_under(prev_close, self._long_sl, close, self._long_sl) or (
                prev_low > self._long_sl >= low
            )
            if tp_hit or sl_hit:
                self._clear_side_state()
                self._run_exit_latch(is_long, is_short)
                return
            if short_sig:
                self._long_open = False
                self._long_tp = self._long_sl = 0.0
                self._close_for_signal(OrderSide.SELL, close)
                return

        if self._short_open and is_short:
            tp_hit = _crossed_under(prev_close, self._short_tp, close, self._short_tp) or (
                prev_low > self._short_tp >= low
            )
            sl_hit = _crossed_over(prev_close, self._short_sl, close, self._short_sl) or (
                prev_high < self._short_sl <= high
            )
            if tp_hit or sl_hit:
                self._clear_side_state()
                self._run_exit_latch(is_long, is_short)
                return
            if long_sig:
                self._short_open = False
                self._short_tp = self._short_sl = 0.0
                self._close_for_signal(OrderSide.BUY, close)
                return

        if self._has_pending():
            return
        if is_long or is_short:
            return
        if long_sig and not self._long_open and self._long_entry_count < int(self.config.max_entries):
            sar = self._psar.sar
            if sar is not None:
                self._open(OrderSide.BUY, close, close - sar)
        elif short_sig and not self._short_open and self._short_entry_count < int(self.config.max_entries):
            sar = self._psar.sar
            if sar is not None:
                self._open(OrderSide.SELL, close, sar - close)

    def _close_for_signal(self, side: OrderSide, close: float) -> None:
        """Opposite-signal exit; stage the new side for when the close has filled."""
        sar = self._psar.sar
        allowed = (
            self._long_entry_count if side == OrderSide.BUY else self._short_entry_count
        ) < int(self.config.max_entries)
        if allowed and sar is not None:
            distance = close - sar if side == OrderSide.BUY else sar - close
            self._pending_reversal = (side, close, distance)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open(self, side: OrderSide, close: float, psar_dist: float) -> None:
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._long_tp = close + psar_dist
            self._long_sl = close - psar_dist
            self._long_open = True
            self._long_entry_count += 1
        else:
            self._short_tp = close - psar_dist
            self._short_sl = close + psar_dist
            self._short_open = True
            self._short_entry_count = 1

    def _clear_side_state(self) -> None:
        self._long_open = self._short_open = False
        self._long_tp = self._long_sl = 0.0
        self._short_tp = self._short_sl = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._vol_short.update_raw(volume)
        self._vol_long.update_raw(volume)
        self._psar.update(high, low, close)
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        if not self._macd_fast.initialized:
            self._prev_close, self._prev_high, self._prev_low = close, high, low
            return None
        self._macd_slow.update_raw(close)
        if not self._macd_slow.initialized:
            self._prev_close, self._prev_high, self._prev_low = close, high, low
            return None
        self._macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(self._macd_line)
        if not (
            self._macd_signal.initialized
            and self._vol_short.initialized
            and self._vol_long.initialized
            and self._psar.initialized
            and self._ema.initialized
        ):
            self._prev_close, self._prev_high, self._prev_low = close, high, low
            return None
        hist = self._macd_line - float(self._macd_signal.value)
        long_vol = float(self._vol_long.value)
        osc = 0.0 if long_vol == 0.0 else 100.0 * (
            float(self._vol_short.value) - long_vol
        ) / long_vol
        prev_hist = self._prev_hist
        ema_val = float(self._ema.value)
        sar = self._psar.sar
        assert sar is not None
        long_sig = (
            prev_hist < 0.0
            and hist > 0.0
            and close > ema_val
            and self._psar.uptrend
            and osc < 0.0
        )
        short_sig = (
            prev_hist > 0.0
            and hist < 0.0
            and close < ema_val
            and not self._psar.uptrend
            and osc > 0.0
        )
        self._prev_hist = hist
        self._prev_close, self._prev_high, self._prev_low = close, high, low
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if not self._open_positions():
            # The closed side's brackets no longer apply (exit, liquidation or reversal).
            self._clear_side_state()
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

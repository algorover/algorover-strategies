from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-sma-macd-rsi-tp-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaCrossSmaMacdRsiTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 8
    ema_slow_length: PositiveInt = 21
    sma_fast_length: PositiveInt = 100
    sma_slow_length: PositiveInt = 200
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossSmaMacdRsiTpFlip(Strategy):
    """EMA cross with SMA, MACD, and RSI filters plus take-profit exits.

    FMZ index 4001 (Multi-Indicator-Trend-Following-Options-Trading-EMA-Cross-Strategy.md).
    Long on EMA cross up with bullish SMA stack, MACD above signal, RSI above 50;
    short on mirrored crossunder. One position at a time; 5% take-profit only per
    Pine (same multiplier formula for both sides). VWAP plotted only in Pine.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and only from a flat account with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed 1-day bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending. After a
    restart the take-profit reference is rebuilt from the cached ``avg_px_open``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and restart rebuild of the take-profit reference.
    """

    def __init__(self, config: EmaCrossSmaMacdRsiTpFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._entry_price = 0.0
        self._position_open = False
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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._position_open:
            # Restart (or unrecorded position): rebuild the take-profit reference from the fill.
            entry = self._position_entry()
            if entry is not None:
                self._entry_price = entry
                self._position_open = True
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._position_open and (is_long or is_short):
            tp = self._entry_price * (1.0 + float(self.config.take_profit_pct) / 100.0)
            if is_long and close >= tp:
                self.close_all_positions(trade_id, reduce_only=True)
                self._position_open = False
                is_long = False
            elif is_short and close <= tp:
                self.close_all_positions(trade_id, reduce_only=True)
                self._position_open = False
                is_short = False
        if not is_long and not is_short:
            self._position_open = False
        if (
            signals is None
            or self._has_pending()
            or self._position_open
            or is_long
            or is_short
        ):
            return
        call_sig, put_sig = signals
        if call_sig:
            side = OrderSide.BUY
        elif put_sig:
            side = OrderSide.SELL
        else:
            return
        if self._enter(side, close):
            self._entry_price = close
            self._position_open = True

    def _position_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._position_open = False
        self._entry_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._position_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_fast = self._prev_ema_fast
        prev_slow = self._prev_ema_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_line = 0.0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
        self._rsi.update_raw(close)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._sma_fast.initialized
            and self._sma_slow.initialized
            and self._macd_signal.initialized
            and self._rsi.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            if self._ema_fast.initialized and self._ema_slow.initialized:
                self._prev_ema_fast = float(self._ema_fast.value)
                self._prev_ema_slow = float(self._ema_slow.value)
            return None
        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        sma100 = float(self._sma_fast.value)
        sma200 = float(self._sma_slow.value)
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value)
        mid = float(self.config.rsi_midline)
        bullish = fast > slow and close > sma100 and close > sma200
        bearish = fast < slow and close < sma100 and close < sma200
        call_sig = (
            crossed_over(prev_fast, prev_slow, fast, slow)
            and bullish
            and macd_line > signal_line
            and rsi_val > mid
        )
        put_sig = (
            crossed_under(prev_fast, prev_slow, fast, slow)
            and bearish
            and macd_line < signal_line
            and rsi_val < mid
        )
        self._prev_ema_fast = fast
        self._prev_ema_slow = slow
        if not trade:
            return call_sig, put_sig
        return call_sig, put_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._entry_price = 0.0
        self._position_open = False
        self._exit_pending = False

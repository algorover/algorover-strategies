from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema1226-macd-rsi-bracket-long"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Ema1226MacdRsiBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 12
    ema_slow: PositiveInt = 26
    ema_filter: PositiveInt = 21
    sma_stop: PositiveInt = 7
    rsi_length: PositiveInt = 14
    rsi_lower: PositiveInt = 50
    rsi_upper: PositiveInt = 70
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    target1_pct: PositiveFloat = 5.0
    target1_exit_pct: PositiveFloat = 50.0
    target2_pct: PositiveFloat = 10.0
    trail_loss_pct: PositiveFloat = 1.0
    use_trailing_stop: bool = True
    use_crossdown_stop: bool = True
    use_sma7_stop: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class Ema1226MacdRsiBracketLong(Strategy):
    """EMA 12/26 golden cross long with MACD/RSI filters and staged exits.

    FMZ index 3249 (Dual-Moving-Average-With-Momentum-Breakout-Strategy.md).
    Default entry mode: ``crossover(EMA12, EMA26)`` with MACD line above signal,
    RSI between 50–70, close above EMA21 and SMA7. Resistance entry mode omitted
    (``Show_12_26_Crossover_and_resistance_Entry=false``). Staged take-profit at
    5% (50% qty) and 10% (remainder); trailing stop on bar low (1%), EMA12/26
    crossdown, optional SMA7 stop. Long-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine cash sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account with no pending orders.
    Partial take-profit exits are reduce-only and never exceed the actual open position.
    The added ``stop_loss_pct`` loss exit (not in the source) closes when a completed bar
    low breaches the percentage from the actual average entry price. Every full exit
    (stop, trailing, crossdown, SMA7, final target) cancels open orders and latches
    reduce-only closing until flat with nothing pending; no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    position-capped partial exits and exit latch.
    """

    def __init__(self, config: Ema1226MacdRsiBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema12 = ExponentialMovingAverage(config.ema_fast)
        self._ema26 = ExponentialMovingAverage(config.ema_slow)
        self._ema21 = ExponentialMovingAverage(config.ema_filter)
        self._sma7 = SimpleMovingAverage(config.sma_stop)
        self._rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(config.macd_fast)
        self._macd_slow = ExponentialMovingAverage(config.macd_slow)
        self._macd_signal = ExponentialMovingAverage(config.macd_signal)
        self._prev_ema12: float | None = None
        self._prev_ema26: float | None = None
        self._prev_close: float | None = None
        self._prev_sma7: float | None = None
        self._trail_stop_price = 0.0
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._tp_stage = 0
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
        entry_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if entry_sig is None or self._has_pending():
            return
        if is_long:
            self._manage_position(bar, close, low)
            if self._exit_pending:
                self._latch_exit(True)
                return
        if entry_sig and not in_position:
            self._enter(OrderSide.BUY, close)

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
        self._reset_trade_state()
        return False

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Unrecorded or short net position in a long-only strategy: exit, never hold it.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_e12 = self._prev_ema12
        prev_e26 = self._prev_ema26
        prev_close = self._prev_close
        prev_sma7 = self._prev_sma7
        self._ema12.update_raw(close)
        self._ema26.update_raw(close)
        self._ema21.update_raw(close)
        self._sma7.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
        if (
            not self._ema12.initialized
            or not self._ema26.initialized
            or not self._ema21.initialized
            or not self._sma7.initialized
            or not self._rsi.initialized
            or not self._macd_signal.initialized
            or prev_e12 is None
            or prev_e26 is None
            or prev_close is None
            or prev_sma7 is None
        ):
            if self._ema12.initialized:
                self._prev_ema12 = float(self._ema12.value)
            if self._ema26.initialized:
                self._prev_ema26 = float(self._ema26.value)
            if self._sma7.initialized:
                self._prev_sma7 = float(self._sma7.value)
            self._prev_close = close
            return None

        e12 = float(self._ema12.value)
        e26 = float(self._ema26.value)
        e21 = float(self._ema21.value)
        sma7 = float(self._sma7.value)
        rsi = float(self._rsi.value)
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        signal_line = float(self._macd_signal.value)
        base = (
            macd_line > signal_line
            and rsi > float(self.config.rsi_lower)
            and rsi < float(self.config.rsi_upper)
            and close > e21
            and close > sma7
        )
        entry_sig = crossed_over(prev_e12, prev_e26, e12, e26) and base

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and self.config.use_trailing_stop:
            candidate = low * (1.0 - float(self.config.trail_loss_pct) / 100.0)
            self._trail_stop_price = max(candidate, self._trail_stop_price)

        if trade and is_long:
            if self.config.use_trailing_stop and close < self._trail_stop_price and close < e12:
                self._close_all()
            elif self.config.use_crossdown_stop and crossed_under(prev_e12, prev_e26, e12, e26):
                self._close_all()
            elif (
                self.config.use_sma7_stop
                and crossed_under(prev_close, prev_sma7, close, sma7)
            ):
                self._close_all()

        self._prev_ema12 = e12
        self._prev_ema26 = e26
        self._prev_sma7 = sma7
        self._prev_close = close
        if not trade:
            return None
        return entry_sig

    def _manage_position(self, bar: Bar, close: float, low: float) -> None:
        entry = self._avg_entry()
        if entry is None or self._entry_quantity <= 0.0:
            return
        high = bar.high.as_double()
        tp1 = entry * (1.0 + float(self.config.target1_pct) / 100.0)
        tp2 = entry * (1.0 + float(self.config.target2_pct) / 100.0)
        stage = self._tp_stage
        if stage < 1 and high >= tp1:
            stage = 1
        if stage < 2 and high >= tp2:
            stage = 2
        if stage > self._tp_stage:
            self._partial_exit(stage)
        if self._tp_stage >= 2 or (
            self._tp_stage >= 1 and float(self.config.target2_pct) <= float(self.config.target1_pct)
        ):
            if high >= tp2:
                self._close_all()

    def _partial_exit(self, stage: int) -> None:
        assert self.instrument is not None
        if stage == 1:
            target_frac = float(self.config.target1_exit_pct) / 100.0
        else:
            target_frac = 1.0
        desired_exited = self._entry_quantity * target_frac
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        # Never reduce more than the actual open position.
        raw_quantity = min(
            max(0.0, desired_exited - self._exited_quantity), float(positions[0].quantity),
        )
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        self._exited_quantity += quantity.as_double()
        self._tp_stage = stage

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _close_all(self) -> None:
        # on_bar runs the exit latch (cancel + reduce-only close until flat) right after.
        self._exit_pending = True
        self._reset_trade_state()

    def _reset_trade_state(self) -> None:
        self._trail_stop_price = 0.0
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._tp_stage = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_quantity = quantity.as_double()
        self._exited_quantity = 0.0
        self._tp_stage = 0
        self._trail_stop_price = 0.0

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
        self._ema12.reset()
        self._ema26.reset()
        self._ema21.reset()
        self._sma7.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._prev_ema12 = None
        self._prev_ema26 = None
        self._prev_close = None
        self._prev_sma7 = None
        self._trail_stop_price = 0.0
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._tp_stage = 0
        self._exit_pending = False

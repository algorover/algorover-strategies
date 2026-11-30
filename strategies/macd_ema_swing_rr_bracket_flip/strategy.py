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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-ema-swing-rr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdEmaSwingRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    swing_high_length: PositiveInt = 7
    swing_low_length: PositiveInt = 7
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    target_stop_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdEmaSwingRrBracketFlip(Strategy):
    """MACD cross with EMA filter and swing-distance bracket exits.

    FMZ index 5646 (震荡交易指标策略MACD-Strategy-Two-Way-Exit-Trading.md).
    Long when ``close > EMA`` and ``crossover(macd, signal)`` with ``macd < 0``;
    short when ``close < EMA`` and ``crossunder(macd, signal)`` with ``macd > 0``.
    Stop/limit from swing low/high distance at entry times ``target_stop_ratio``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine equity-scaled qty replaced
    by managed ``order_fraction``.

    Managed runtime: entries go only through the shared capital-fraction decision
    with the Runtime exposure snapshot, only when flat with no pending orders (no
    single-order reversal). A bracket stop or target hit cancels open orders and
    closes reduce-only, latched until flat with nothing pending; the stop is anchored
    at the actual average entry price and runs before the pending-order gate. The
    swing risk distance is not a preset, so a net position without recorded entry
    state (restart) or without a strategy position record is closed via the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    orphan-position close.
    """

    def __init__(self, config: MacdEmaSwingRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._highs: deque[float] = deque(maxlen=int(config.swing_high_length))
        self._lows: deque[float] = deque(maxlen=int(config.swing_low_length))
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._risk_long = 0.0
        self._risk_short = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._entry_side: OrderSide | None = None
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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A position whose entry swing risk was not recorded here (restart) or that has
        # no strategy position record cannot rebuild its bracket: close it.
        orphan = in_position and (
            (is_long and self._entry_side != OrderSide.BUY)
            or (is_short and self._entry_side != OrderSide.SELL)
            or not self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )
        bracket_hit = (
            is_long and self._stop_price > 0.0
            and (low <= self._stop_price or high >= self._take_profit)
        ) or (
            is_short and self._stop_price > 0.0
            and (high >= self._stop_price or low <= self._take_profit)
        )
        if self._exit_pending or orphan or bracket_hit:
            self._clear_bracket()
            self._entry_side = None
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            in_position = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        if not in_position:
            self._entry_side = None
        if self.portfolio.is_flat(trade_id):
            long_sig, short_sig = signals
            if long_sig:
                self._enter(OrderSide.BUY, close)
            elif short_sig:
                self._enter(OrderSide.SELL, close)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal

        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)
        self._macd.update_raw(close)
        if not self._ema.initialized or not self._macd.initialized:
            return None
        if len(self._highs) < int(self.config.swing_high_length):
            return None
        if len(self._lows) < int(self.config.swing_low_length):
            return None

        ema = float(self._ema.value)
        macd_line = self._macd.line
        signal_line = float(self._macd.signal.value)
        swing_high = max(self._highs)
        swing_low = min(self._lows)

        long_sig = short_sig = False
        if trade and prev_macd is not None and prev_signal is not None:
            flat = self.portfolio is None or self.portfolio.is_flat(self.config.instrument_id)
            if flat:
                if (
                    close > ema
                    and _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
                    and macd_line < 0.0
                ):
                    long_sig = True
                    self._risk_long = (close - swing_low) / close
                elif (
                    close < ema
                    and _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
                    and macd_line > 0.0
                ):
                    short_sig = True
                    self._risk_short = (swing_high - close) / close

        if self.portfolio is not None and self.portfolio.is_net_long(self.config.instrument_id):
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                entry = float(positions[0].avg_px_open)
                self._stop_price = entry * (1.0 - self._risk_long)
                self._take_profit = entry * (
                    1.0 + float(self.config.target_stop_ratio) * self._risk_long
                )
        elif self.portfolio is not None and self.portfolio.is_net_short(self.config.instrument_id):
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                entry = float(positions[0].avg_px_open)
                self._stop_price = entry * (1.0 + self._risk_short)
                self._take_profit = entry * (
                    1.0 - float(self.config.target_stop_ratio) * self._risk_short
                )

        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return None
        return long_sig, short_sig

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        risk = self._risk_long if side == OrderSide.BUY else self._risk_short
        self._stop_price = price * (1.0 - risk) if side == OrderSide.BUY else price * (1.0 + risk)
        rr = float(self.config.target_stop_ratio)
        self._take_profit = (
            price * (1.0 + rr * risk) if side == OrderSide.BUY else price * (1.0 - rr * risk)
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._entry_side = side

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._entry_side = None
        self._exit_pending = False
        self._ema.reset()
        self._macd.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._risk_long = 0.0
        self._risk_short = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0

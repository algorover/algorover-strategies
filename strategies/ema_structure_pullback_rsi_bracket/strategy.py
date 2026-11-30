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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-structure-pullback-rsi-bracket"

class EmaStructurePullbackRsiBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 25
    ema_mid_period: PositiveInt = 50
    ema_slow_period: PositiveInt = 200
    rsi_length: PositiveInt = 14
    structure_lookback: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.015
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStructurePullbackRsiBracket(Strategy):
    """EMA trend pullback with structure break and symmetric percent brackets.

    FMZ index 4336 (Multi-Trend-Following-and-Structure-Breakout-Strategy.md).
    Long when price above rising EMA200, pulls back to EMA25/50, RSI above 50,
    breaks 5-bar high with bullish close; short mirrored. Pine fixed 10/15 pip
    brackets converted to 1.0%/1.5% of entry for crypto. Source ``period: 1d``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only while flat with no pending orders. A bracket hit
    on a completed bar cancels open orders and closes reduce-only through a persistent
    exit latch until actually flat. After a restart with an open position but no bracket
    state, the brackets are rebuilt from the actual average entry price; a net position
    without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    """

    def __init__(self, config: EmaStructurePullbackRsiBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        if not 0.001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=int(config.structure_lookback) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.structure_lookback) + 1)
        self._prev_ema_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending
        if in_position and not exit_now:
            if self._stop_price <= 0.0 and not self._rebuild_brackets(long=is_long):
                exit_now = True  # net position without a strategy record: do not hold unprotected
            elif is_long:
                exit_now = low <= self._stop_price or high >= self._take_profit_price
            else:
                exit_now = high >= self._stop_price or low <= self._take_profit_price
        if exit_now:
            if self._latch_exit(in_position):
                self._advance(bar, trade=True)
                return
            is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending() or is_long or is_short:
            return
        buy_sig, sell_sig = signals
        close = bar.close.as_double()
        if buy_sig:
            self._set_brackets(close, long=True)
            self._enter(OrderSide.BUY, close)
        elif sell_sig:
            self._set_brackets(close, long=False)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        lb = int(self.config.structure_lookback)
        prev_high = max(list(self._highs)[:-1]) if len(self._highs) >= lb + 1 else None
        prev_low = min(list(self._lows)[:-1]) if len(self._lows) >= lb + 1 else None

        self._highs.append(high)
        self._lows.append(low)
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)

        if not (
            prev_high is not None
            and prev_low is not None
            and self._ema_fast.initialized
            and self._ema_mid.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
        ):
            return None

        ema_slow = float(self._ema_slow.value)
        rising = self._prev_ema_slow is not None and ema_slow > self._prev_ema_slow
        falling = self._prev_ema_slow is not None and ema_slow < self._prev_ema_slow
        self._prev_ema_slow = ema_slow
        ema_fast = float(self._ema_fast.value)
        ema_mid = float(self._ema_mid.value)
        rsi = float(self._rsi.value)

        uptrend = close > ema_slow and rising
        downtrend = close < ema_slow and falling
        pullback_long = low <= ema_fast or low <= ema_mid
        pullback_short = high >= ema_fast or high >= ema_mid
        bos_long = high > prev_high
        bos_short = low < prev_low
        bullish = close > open_px
        bearish = close < open_px

        buy = uptrend and pullback_long and rsi > 50.0 and bos_long and bullish
        sell = downtrend and pullback_short and rsi < 50.0 and bos_short and bearish
        if not trade:
            return buy, sell
        return buy, sell

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _rebuild_brackets(self, *, long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_brackets(entry, long=long)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            self._clear_brackets()
            return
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
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_ema_slow = None
        self._clear_brackets()
        self._exit_pending = False

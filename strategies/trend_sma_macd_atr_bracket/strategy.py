from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-sma-macd-atr-bracket"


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
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class TrendSmaMacdAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_sma_period: PositiveInt = 100
    fast_sma_period: PositiveInt = 15
    slow_sma_period: PositiveInt = 45
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 3.0
    risk_reward_ratio: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    warmup_days: PositiveInt = 120


class TrendSmaMacdAtrBracket(Strategy):
    """Trend SMA + fast/slow SMA cross + MACD with ATR bracket exits.

    FMZ index 3062 (基于动态多均线与MACD指标的XAUUSD交易策略Dynamic-Multi-SMA-and-MACD-based-XAUUSD-Trading-Strategy.md).
    Executable Pine: long when close > SMA(100), crossover(SMA15, SMA45), macdLine > signalLine;
    short symmetric with (signalLine - macdLine) > 0. Bracket stop/limit at entry close
    ± ATR x ``atr_multiplier`` and ``risk_reward_ratio`` times that distance (source 3 / 6;
    preset 2.0 / 2.0). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. XAUUSD has no Binance
    perp; the preset uses HYPEUSDT-PERP as a liquid crypto proxy (BTC/ETH/SOL are alternatives).

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    The ATR stop / target latch reduce-only closes until flat; a position without recorded
    bracket levels (restart) is closed through the same latch.
    """

    def __init__(self, config: TrendSmaMacdAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.fast_sma_period >= config.slow_sma_period:
            raise ValueError("fast_sma_period must be less than slow_sma_period")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._trend = SimpleMovingAverage(int(config.trend_sma_period))
        self._fast = SimpleMovingAverage(int(config.fast_sma_period))
        self._slow = SimpleMovingAverage(int(config.slow_sma_period))
        self._macd = _Macd(
            int(config.macd_fast_period),
            int(config.macd_slow_period),
            int(config.macd_signal_period),
        )
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or not self._atr.initialized:
            return
        if not long_sig and not short_sig:
            return

        offset = float(self._atr.value) * float(self.config.atr_multiplier)
        reward = offset * float(self.config.risk_reward_ratio)
        side = None
        closing = False
        if long_sig and not is_long:
            side = OrderSide.BUY
            closing = is_short
        elif short_sig and not is_short:
            side = OrderSide.SELL
            closing = is_long
        if side is None:
            return
        if closing:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close, offset, reward)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, offset, reward)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._trend.update_raw(close)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._macd.update_raw(close)
        self._atr.handle_bar(bar)

        long_sig = short_sig = False
        if (
            trade
            and self._trend.initialized
            and self._fast.initialized
            and self._slow.initialized
            and self._macd.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            trend_val = float(self._trend.value)
            macd_line = self._macd.line
            signal_line = float(self._macd.signal.value)
            bullish_cross = prev_fast <= prev_slow and fast_val > slow_val
            bearish_cross = prev_fast >= prev_slow and fast_val < slow_val
            if close > trend_val and bullish_cross and macd_line > signal_line:
                long_sig = True
            if close < trend_val and bearish_cross and (signal_line - macd_line) > 0.0:
                short_sig = True
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        elif self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return long_sig, short_sig

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source ATR stop / target; missing levels (restart) close the position."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, offset: float, reward: float) -> None:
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
        if side == OrderSide.BUY:
            self._stop_price = price - offset
            self._take_profit_price = price + reward
        else:
            self._stop_price = price + offset
            self._take_profit_price = price - reward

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Clear the bracket levels once the position is closed."""
        self._clear_brackets()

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._trend.reset()
        self._fast.reset()
        self._slow.reset()
        self._macd.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-sma-trend-confirm-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineMacdSmaSignal:
    """MACD line minus SMA(MACD, signal_len) per Pine source."""

    def __init__(self, fast: int, slow: int, signal_len: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal_len = signal_len
        self._macd_history: deque[float] = deque(maxlen=signal_len)
        self.macd = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self._fast.initialized
            and self._slow.initialized
            and len(self._macd_history) == self._signal_len
        )

    def update_raw(self, price: float) -> None:
        self._fast.update_raw(price)
        self._slow.update_raw(price)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = float(self._fast.value) - float(self._slow.value)
        self._macd_history.append(self.macd)
        if len(self._macd_history) < self._signal_len:
            return
        self.signal = sum(self._macd_history) / float(self._signal_len)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._macd_history.clear()
        self.macd = 0.0
        self.signal = 0.0


class MacdSmaTrendConfirmBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 13
    macd_slow: PositiveInt = 21
    macd_signal: PositiveInt = 8
    trend_sma_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdSmaTrendConfirmBracketFlip(Strategy):
    """MACD signal cross with SMA trend filter and percent brackets.

    FMZ index 5401 (趋势跟踪与动量交易相结合的双重MACD优化策略-Dual-MACD-Optimization-Strategy-Combining-Trend-Following-and-Momentum-Trading.md).
    Buy on ``crossover(signal, macd)`` with close above SMA(50); sell on
    ``crossunder(signal, macd)`` with close below SMA; delayed one-bar repeat per Pine;
    1% stop / 2% take-profit brackets. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A flip closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    A bracket exit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; no entry on that path. After a restart an open position without
    bracket state rebuilds both levels from the actual average entry price; a net
    position without a strategy position record is closed through the latch.
    """

    def __init__(self, config: MacdSmaTrendConfirmBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be positive and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _PineMacdSmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._trend_sma = SimpleMovingAverage(int(config.trend_sma_length))
        self._prev_macd: tuple[float, float] | None = None
        self._prev_cross_over = False
        self._prev_cross_under = False
        self._prev_trend_up = False
        self._prev_trend_down = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._open_positions()):
            if self._latch_exit(in_position):
                # Keep indicators current while the exit latch is active; no entry on this path.
                self._advance(bar, trade=False)
                return
            is_long = is_short = False
        if (is_long or is_short) and self._stop_price <= 0.0:
            self._rebuild_brackets(long=is_long)
        if (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low):
            self._latch_exit(True)
            self._advance(bar, trade=False)
            return

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        if signals["buy"] and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["sell"] and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev = self._prev_macd

        self._macd.update_raw(close)
        self._trend_sma.update_raw(close)
        if not self._macd.initialized or not self._trend_sma.initialized:
            return None

        macd = self._macd.macd
        signal = self._macd.signal
        trend_up = close > float(self._trend_sma.value)
        trend_down = close < float(self._trend_sma.value)

        cross_over = cross_under = False
        if prev is not None:
            prev_signal, prev_macd = prev
            cross_over = _crossed_over(prev_signal, prev_macd, signal, macd)
            cross_under = _crossed_under(prev_signal, prev_macd, signal, macd)

        buy_now = sell_now = False
        if trade:
            buy_now = (cross_over and trend_up) or (self._prev_cross_over and self._prev_trend_up)
            sell_now = (cross_under and trend_down) or (
                self._prev_cross_under and self._prev_trend_down
            )

        self._prev_macd = (signal, macd)
        self._prev_cross_over = cross_over
        self._prev_cross_under = cross_under
        self._prev_trend_up = trend_up
        self._prev_trend_down = trend_down
        if not trade:
            return None
        return {"buy": buy_now, "sell": sell_now}

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_brackets(self, *, long: bool) -> None:
        """Restart recovery: rebuild both bracket levels from the actual average entry price."""
        positions = self._open_positions()
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry > 0.0:
            self._set_brackets(long=long, entry=entry)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            # Source brackets anchor to the signal close of the entry bar.
            self._set_brackets(long=side == OrderSide.BUY, entry=price)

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

    def on_position_closed(self, event) -> None:
        self._clear_brackets()
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd.reset()
        self._trend_sma.reset()
        self._prev_macd = None
        self._prev_cross_over = False
        self._prev_cross_under = False
        self._prev_trend_up = False
        self._prev_trend_down = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

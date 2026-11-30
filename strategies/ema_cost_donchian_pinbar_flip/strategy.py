from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cost-donchian-pinbar-flip"


def _bull_pinbar(open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    if close > open_:
        return (open_ - low) > 0.66 * span
    return (close - low) > 0.9 * span


def _bear_pinbar(open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    if close > open_:
        return (high - close) > 0.75 * span
    return (high - open_) > 0.9 * span


class EmaCostDonchianPinbarFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_length: PositiveInt = 50
    donchian_lag: PositiveInt = 5
    ema_short_length: PositiveInt = 15
    sma_mid_length: PositiveInt = 120
    sma_long_length: PositiveInt = 220
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaCostDonchianPinbarFlip(Strategy):
    """EMA trend with lagged Donchian breakout entries and pin-bar closes.

    FMZ index 5460 (趋势顺应海龟交易策略Turtle-trend-Following-Strategy.md).
    Short when close exceeds lagged highest high under bearish EMA/SMA stack;
    long when close falls below lagged lowest low under bullish stack. Pin bars
    close the active leg. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. When a pin-bar close or an opposite signal requires closing
    the open position, the close is submitted reduce-only first and the new entry is
    deferred until ``on_position_closed`` proves the account flat with no pending orders.
    An added V3 loss exit (``stop_loss_pct`` from the actual average entry price, checked
    on completed bars) cancels open orders and latches reduce-only closing until flat
    with nothing pending; a net position without a strategy position record (e.g. after
    a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    added stop from the actual fill and exit latch.
    """

    def __init__(self, config: EmaCostDonchianPinbarFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._sma_mid = SimpleMovingAverage(int(config.sma_mid_length))
        self._sma_long = SimpleMovingAverage(int(config.sma_long_length))
        cap = int(config.donchian_length)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._shallow_history: deque[float] = deque(maxlen=int(config.donchian_lag) + 1)
        self._deep_history: deque[float] = deque(maxlen=int(config.donchian_lag) + 1)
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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, bull_pin, bear_pin = signals

        closing = False
        if bull_pin and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
            closing = True
        if bear_pin and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
            closing = True

        if short_sig and not is_short:
            side = OrderSide.SELL
        elif long_sig and not is_long:
            side = OrderSide.BUY
        else:
            return
        if closing or is_long or is_short:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool):
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_short.update_raw(close)
        self._sma_mid.update_raw(close)
        self._sma_long.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)

        if len(self._highs) < int(self.config.donchian_length):
            return None
        if not all(
            [
                self._ema_short.initialized,
                self._sma_mid.initialized,
                self._sma_long.initialized,
            ]
        ):
            return None

        shallow = max(self._highs)
        deep = min(self._lows)
        self._shallow_history.append(shallow)
        self._deep_history.append(deep)
        lag = int(self.config.donchian_lag)
        if len(self._shallow_history) <= lag:
            return None

        ema_val = float(self._ema_short.value)
        sma_long = float(self._sma_long.value)
        shallow_lag = list(self._shallow_history)[-lag - 1]
        deep_lag = list(self._deep_history)[-lag - 1]
        long_trend = ema_val > sma_long and open_ > sma_long
        short_trend = ema_val < sma_long
        bull_pin = _bull_pinbar(open_, high, low, close)
        bear_pin = _bear_pinbar(open_, high, low, close)

        if not trade:
            return None
        long_sig = close < deep_lag and long_trend
        short_sig = close > shallow_lag and short_trend
        return long_sig, short_sig, bull_pin, bear_pin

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._shallow_history.clear()
        self._deep_history.clear()
        self._exit_pending = False
        self._deferred_entry = None

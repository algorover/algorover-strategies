from __future__ import annotations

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

STRATEGY_SLUG = "macd-ma-spread-bracket"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)


class MacdMaSpreadBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    ma_fast: PositiveInt = 5
    ma_mid: PositiveInt = 25
    ma_slow: PositiveInt = 45
    ma_spread_min_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 6.0
    stop_loss_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdMaSpreadBracket(Strategy):
    """MACD EMA cross with SMA spread filter and percent bracket exits.

    FMZ index 3291 (Multiple-Moving-Average-Trading-Strategy.md).
    Long/short on MACD/signal cross when abs(SMA25-SMA45)/close exceeds spread
    threshold. ZLSMA is plot-only in Pine and omitted. Pine absolute spread/TP/SL
    offsets converted to ``ma_spread_min_pct`` and ``take_profit_pct``/``stop_loss_pct``.
    Source ``period: 1d`` on ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal (including one on
    a bracket-exit bar) closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders. A
    plain bracket exit latches (cancel open orders, keep closing reduce-only) until
    actually flat with nothing pending. After a restart without recorded brackets they are
    rebuilt from the actual average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe brackets and exit latch.
    """

    def __init__(self, config: MacdMaSpreadBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _MacdEmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._sma5 = SimpleMovingAverage(int(config.ma_fast))
        self._sma25 = SimpleMovingAverage(int(config.ma_mid))
        self._sma45 = SimpleMovingAverage(int(config.ma_slow))
        self._prev_macd = self._prev_signal = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return
        enter_long, enter_short = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if in_position and self._bracket_hit(high, low, is_long):
            self._clear_brackets()
            # Source exits on the bracket; an opposite signal on the same bar re-enters.
            if is_long and enter_short:
                self._stage(OrderSide.SELL, close, opposite_open=True)
            elif is_short and enter_long:
                self._stage(OrderSide.BUY, close, opposite_open=True)
            else:
                self._latch_exit(True)
            return
        if enter_long and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif enter_short and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _bracket_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a strategy position record: exit rather than hold.
                return True
            self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, avg)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_macd, prev_signal = self._prev_macd, self._prev_signal
        self._macd.update(close)
        self._sma5.update_raw(close)
        self._sma25.update_raw(close)
        self._sma45.update_raw(close)
        if not (
            self._macd.initialized
            and self._sma5.initialized
            and self._sma25.initialized
            and self._sma45.initialized
        ):
            if self._macd.initialized:
                self._prev_macd, self._prev_signal = self._macd.line, self._macd.signal
            return None
        spread_ok = (
            abs(float(self._sma25.value) - float(self._sma45.value)) / close
            > float(self.config.ma_spread_min_pct) / 100.0
        )
        enter_long = spread_ok and crossed_over(
            prev_macd, prev_signal, self._macd.line, self._macd.signal
        )
        enter_short = spread_ok and crossed_under(
            prev_macd, prev_signal, self._macd.line, self._macd.signal
        )
        self._prev_macd, self._prev_signal = self._macd.line, self._macd.signal
        if not trade:
            return None
        return enter_long, enter_short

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
        self._set_brackets(side, price)

    def _set_brackets(self, side: OrderSide, price: float) -> None:
        tp_pct = float(self.config.take_profit_pct) / 100.0
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit_price = price * (1.0 + tp_pct)
            self._stop_price = price * (1.0 - sl_pct)
        else:
            self._take_profit_price = price * (1.0 - tp_pct)
            self._stop_price = price * (1.0 + sl_pct)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._prev_macd = self._prev_signal = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

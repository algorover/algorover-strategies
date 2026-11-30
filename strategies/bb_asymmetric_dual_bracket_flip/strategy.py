from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbAsymmetricDualBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_bb_length: PositiveInt = 25
    long_bb_mult: PositiveFloat = 2.9
    short_bb_length: PositiveInt = 36
    short_bb_mult: PositiveFloat = 3.2
    allow_long: bool = True
    allow_short: bool = True
    long_take_profit_pct: PositiveFloat = 0.065
    long_stop_loss_pct: PositiveFloat = 0.04
    short_take_profit_pct: PositiveFloat = 0.025
    short_stop_loss_pct: PositiveFloat = 0.04
    warmup_days: PositiveInt = 90


class BbAsymmetricDualBracketFlip(Strategy):
    """Asymmetric dual Bollinger entries with percent brackets and signal closes.

    FMZ index 3374 (Index-Trading-Strategy-Based-on-Bollinger-Bands.md). Long on
    ``crossover(close, lower)`` where ``lower = sma(25) - 2.9*stdev(25)``; short on
    ``crossunder(close, upper)`` where ``upper = sma(25) + 3.2*stdev(36)``. Bracket
    TP/SL match Pine ``strategy.exit`` (``entry ± close*pct`` refreshed each bar);
    opposite-band cross closes open leg. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-14: refresh percent brackets from current close each bar
    (Pine re-issues ``strategy.exit`` every bar; was fixed at entry only).
    """

    def __init__(self, config: BbAsymmetricDualBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        long_len = int(config.long_bb_length)
        short_len = int(config.short_bb_length)
        self._closes: deque[float] = deque(maxlen=max(long_len, short_len) + 1)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._side: OrderSide | None = None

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
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        buy_entry, sell_entry = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._refresh_brackets(close)
            if self._bracket_hit(bar):
                self._close_position_reduce_only()
                self._reset_bracket()
                is_long = is_short = False
        if is_long and sell_entry:
            self._close_position_reduce_only()
            self._reset_bracket()
            is_long = False
        if is_short and buy_entry:
            self._close_position_reduce_only()
            self._reset_bracket()
            is_short = False
        if self.config.allow_long and buy_entry and not is_long:
            if is_short:
                self._close_position_reduce_only()
                self._reset_bracket()
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and sell_entry and not is_short:
            if is_long:
                self._close_position_reduce_only()
                self._reset_bracket()
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        long_len = int(self.config.long_bb_length)
        short_len = int(self.config.short_bb_length)
        if len(self._closes) < max(long_len, short_len):
            return None
        closes = list(self._closes)
        long_window = closes[-long_len:]
        short_window = closes[-short_len:]
        basis = sum(long_window) / long_len
        long_dev = float(self.config.long_bb_mult) * sqrt(
            sum((x - sum(long_window) / long_len) ** 2 for x in long_window) / long_len,
        )
        short_dev = float(self.config.short_bb_mult) * sqrt(
            sum((x - sum(short_window) / short_len) ** 2 for x in short_window) / short_len,
        )
        lower = basis - long_dev
        upper = basis + short_dev
        return basis, upper, lower

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        self._closes.append(close)
        bands = self._bands()
        if bands is None or prev_close is None or prev_lower is None or prev_upper is None:
            if bands is not None:
                _, upper, lower = bands
                self._prev_close = close
                self._prev_lower = lower
                self._prev_upper = upper
            return None
        _, upper, lower = bands
        buy_entry = _crossed_over(prev_close, prev_lower, close, lower)
        sell_entry = _crossed_under(prev_close, prev_upper, close, upper)
        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return buy_entry, sell_entry

    def _bracket_hit(self, bar: Bar) -> bool:
        if self._side is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._side == OrderSide.BUY:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

    def _refresh_brackets(self, close: float) -> None:
        if self._side is None:
            return
        if self._side == OrderSide.BUY:
            tp = float(self.config.long_take_profit_pct)
            sl = float(self.config.long_stop_loss_pct)
            self._take_profit_price = self._entry_price + close * tp
            self._stop_price = self._entry_price - close * sl
            return
        tp = float(self.config.short_take_profit_pct)
        sl = float(self.config.short_stop_loss_pct)
        self._take_profit_price = self._entry_price - close * tp
        self._stop_price = self._entry_price + close * sl

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._side = side
        self._entry_price = price
        self._refresh_brackets(price)

    def _reset_bracket(self) -> None:
        self._side = None
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position_reduce_only(self) -> None:
        trade_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        if not positions:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        position = positions[0]
        qty = abs(float(position.quantity))
        if qty <= 0.0:
            return
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)
        except ValueError:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if position.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=trade_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double() if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-asymmetric-dual-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-asymmetric-dual-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._reset_bracket()

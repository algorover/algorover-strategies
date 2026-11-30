from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "williams-r-ma-cross-pct-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class WilliamsRMaCrossPctBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    williams_length: PositiveInt = 14
    cross_threshold: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 2.0
    ma_length: PositiveInt = 200
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WilliamsRMaCrossPctBracket(Strategy):
    """Williams %R cross with SMA trend filter and percent brackets.

    FMZ index 4366 (威廉指标交叉结合移动平均线过滤的交易策略Williams-R-Crossover-Strategy-with-Moving-Average-Filter.md).
    Long on ``crossover(wr, -50-cross)`` with close above SMA(200); short on crossunder
    with close below. Brackets from Pine 30/20 pip literals at BTC scale →
    ``take_profit_pct``/``stop_loss_pct``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-19: match Pine bar order (entry/flip before bracket close).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry to ``on_position_closed`` once flat with nothing
    pending. The source percent stop/take-profit (close vs entry) is evaluated on every
    completed bar; a hit latches (cancel open orders, keep closing) until flat. After a
    restart the brackets are rebuilt from the actual average fill, and a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    every-bar bracket evaluation, exit latch and restart guard.
    """

    def __init__(self, config: WilliamsRMaCrossPctBracketConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.williams_length))
        self._lows: deque[float] = deque(maxlen=int(config.williams_length))
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._prev_wr: float | None = None
        self._entry_price = 0.0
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
        signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        # Pine evaluates strategy.entry before strategy.close on each bar.
        side = None
        if signal == "long" and not is_long:
            side = OrderSide.BUY
        elif signal == "short" and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if is_long or is_short:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (side, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(side, close)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if not (is_long or is_short):
            return
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart: rebuild the brackets from the actual average fill.
            entry = self._recorded_entry()
            if entry is None:
                self._latch_exit(True)
                return
            self._set_bracket_prices(entry, OrderSide.BUY if is_long else OrderSide.SELL)
        if is_long:
            exit_long = close >= self._take_profit_price or close <= self._stop_price
            if exit_long:
                self._latch_exit(True)
        else:
            exit_short = close <= self._take_profit_price or close >= self._stop_price
            if exit_short:
                self._latch_exit(True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _recorded_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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


    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ma.update_raw(close)

        if len(self._highs) < self._highs.maxlen or not self._ma.initialized:
            return None

        hh = max(self._highs)
        ll = min(self._lows)
        span = hh - ll
        wr = -50.0 if span == 0.0 else -100.0 * (hh - close) / span

        signal: str | None = None
        if self._prev_wr is not None:
            long_level = -50.0 - float(self.config.cross_threshold)
            short_level = -50.0 + float(self.config.cross_threshold)
            ma_val = float(self._ma.value)
            if _crossed_over(self._prev_wr, long_level, wr, long_level) and close > ma_val:
                signal = "long"
            elif _crossed_under(self._prev_wr, short_level, wr, short_level) and close < ma_val:
                signal = "short"

        self._prev_wr = wr
        return signal if trade else None

    def _set_bracket_prices(self, close: float, side: OrderSide) -> None:
        self._entry_price = close
        # Scale by 100 before dividing so exact percent boundaries are not missed.
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if side == OrderSide.BUY:
            self._take_profit_price = close * (100.0 + tp) / 100.0
            self._stop_price = close * (100.0 - sl) / 100.0
        else:
            self._take_profit_price = close * (100.0 - tp) / 100.0
            self._stop_price = close * (100.0 + sl) / 100.0

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._set_bracket_prices(price, side)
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
        self._highs.clear()
        self._lows.clear()
        self._ma.reset()
        self._prev_wr = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

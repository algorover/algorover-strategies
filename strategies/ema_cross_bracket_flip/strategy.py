from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-cross-bracket-flip"


class EmaCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 10
    ema_long_length: PositiveInt = 20
    take_profit_pct: PositiveFloat = 0.6
    stop_loss_pct: PositiveFloat = 0.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossBracketFlip(Strategy):
    """EMA crossover flip with percent bracket exits.

    FMZ index 4856 (海龟突破EMA交叉策略Turtle-Breakout-EMA-Cross-Strategy.md).
    Executable Pine: ``ta.crossover/crossunder(ema10, ema20)`` opens long/short
    with ``strategy.exit`` brackets. Pine point TP/SL (600/200) map to 0.6%/0.2%
    of entry. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The percent stop fixed at the entry signal close is the loss exit; a
    position without recorded brackets (restart/external) is re-bracketed from the actual
    ``avg_px_open``, or closed when no position record exists. Bracket exits latch (cancel
    open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart re-bracketing and exit latch.
    """

    def __init__(self, config: EmaCrossBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if config.take_profit_pct >= 100:
            raise ValueError("take_profit_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            self._clear_brackets()
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        self._clear_brackets()
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(long=side == OrderSide.BUY, entry=close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        short = float(self._ema_short.value)
        long = float(self._ema_long.value)
        self._prev_short = short
        self._prev_long = long

        if (
            not self._ema_short.initialized
            or not self._ema_long.initialized
            or prev_short is None
            or prev_long is None
        ):
            return None
        if not trade:
            return None

        return {
            "long": _crossed_over(prev_short, prev_long, short, long),
            "short": _crossed_under(prev_short, prev_long, short, long),
        }

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart/external position: rebuild the brackets from the actual average entry.
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True
            self._set_brackets(long=long, entry=entry)
        if long:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._ema_short.reset()
        self._ema_long.reset()
        self._prev_short = None
        self._prev_long = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

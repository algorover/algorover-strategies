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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-trend-filter-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaTrendFilterPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 20
    slow_ma_length: PositiveInt = 50
    trend_filter_length: PositiveInt = 200
    use_trend_filter: bool = True
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaTrendFilterPctBracketFlip(Strategy):
    """EMA cross flip with 200 EMA trend filter and percent brackets.

    FMZ index 4658 (摆动交易策略Swing-Trading-Strategy.md). Bozz strategy: long
    on fast EMA crossing above slow EMA when price is above the 200 EMA filter;
    short on bearish cross below the filter. One percent stop and take-profit
    brackets when swing-trading mode is off (Pine default). Pine 10x leverage
    sizing replaced by managed ``order_fraction``. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The percent brackets are fixed from the entry
    signal close; after a restart without bracket state they are rebuilt from the
    actual average fill.
    Exits latch (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending; no entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: EmaTrendFilterPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if not 0.1 <= config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ma_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ma_length))
        self._trend = ExponentialMovingAverage(int(config.trend_filter_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._bracket_entry = 0.0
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        unprotected = not self._rebuild_brackets_if_missing(is_long, is_short)
        bracket_hit = (
            in_position and not unprotected and self._bracket_hit(long=is_long, high=high, low=low)
        )
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending or unprotected or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if buy_sig:
            if not is_long:
                self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif sell_sig:
            if not is_short:
                self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open one position; fix the percent brackets on the signal close only on submit."""
        if self._enter(side, price):
            self._bracket_entry = price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        del trade
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._trend.update_raw(close)
        if not (
            self._fast.initialized
            and self._slow.initialized
            and self._trend.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            if self._fast.initialized and self._slow.initialized:
                self._prev_fast = float(self._fast.value)
                self._prev_slow = float(self._slow.value)
            return False, False
        fast_val = float(self._fast.value)
        slow_val = float(self._slow.value)
        trend_val = float(self._trend.value)
        uptrend = (not self.config.use_trend_filter) or close > trend_val
        downtrend = (not self.config.use_trend_filter) or close < trend_val
        buy_sig = _crossed_over(prev_fast, prev_slow, fast_val, slow_val) and uptrend
        sell_sig = _crossed_under(prev_fast, prev_slow, fast_val, slow_val) and downtrend
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        return buy_sig, sell_sig

    def _rebuild_brackets_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild missing brackets (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if not (is_long or is_short) or self._bracket_entry > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        average = max((float(p.avg_px_open) for p in positions), default=0.0)
        if average <= 0.0:
            return False
        self._bracket_entry = average
        return True

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        entry = self._bracket_entry
        if entry <= 0.0:
            return False
        stop = float(self.config.stop_loss_pct)
        take = float(self.config.take_profit_pct)
        if long:
            return low * 100.0 <= entry * (100.0 - stop) or high * 100.0 >= entry * (100.0 + take)
        return high * 100.0 >= entry * (100.0 + stop) or low * 100.0 <= entry * (100.0 - take)

    def _clear_brackets(self) -> None:
        self._bracket_entry = 0.0

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        # The closed position's brackets never carry over to the next position.
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._prev_fast = self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

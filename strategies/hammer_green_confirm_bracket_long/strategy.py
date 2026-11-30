from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hammer-green-confirm-bracket-long"


class HammerGreenConfirmBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_target_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class HammerGreenConfirmBracketLong(Strategy):
    """Red hammer on prior bar plus green confirm bar long with bracket.

    FMZ index 4707 (日内锤子反转形态多头策略Intraday-Hammer-Reversal-Pattern-Long-Strategy.md).
    Prior bar must be a red hammer (small body, long lower wick, tiny upper wick);
    current bar green with low above hammer low. Stop at hammer low; take-profit at
    entry close times ``profit_target_mult`` (Pine ``close * 1.5``). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. The port records the stop from the
    signal bar low (``_prev_low`` after the bar update).

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the fixed Pine quantity). The bracket stop
    is the loss exit: when a completed bar low reaches it, open orders are cancelled and
    the position is closed reduce-only through a persistent latch until flat with
    nothing pending, with no entry on that bar. A position without recorded bracket
    state (restart) or without a strategy position record is closed through the same
    latch. An entry signal on a take-profit bar opens only after ``on_position_closed``
    proves the account flat with no pending orders.

    Changelog:
    - 2026-08-19: initial port.
    - 2026-09-26: Strategy Refactor V3 managed sizing, latched bracket stop, restart
      protection and close-then-open re-entry.
    """

    def __init__(self, config: HammerGreenConfirmBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.profit_target_mult <= 1.0:
            raise ValueError("profit_target_mult must be above 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_open: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: float | None = None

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
        trade_id = self.config.instrument_id
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        entry_sig, close, high, low = signals

        take_profit_closed = False
        if is_long and high >= self._take_profit_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            take_profit_closed = True
            is_long = False

        if entry_sig and not is_long:
            self._stop_price = self._prev_low if self._prev_low is not None else low
            self._take_profit_price = close * float(self.config.profit_target_mult)
            if take_profit_closed:
                self._deferred_entry = close
            else:
                self._enter(close)

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        """Bracket stop, or no protectable state (restart / missing strategy record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long or self._stop_price <= 0.0:
            return True
        return low <= self._stop_price

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, float, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        entry = False
        if (
            self._prev_open is not None
            and self._prev_high is not None
            and self._prev_low is not None
            and self._prev_close is not None
        ):
            hammer = self._is_hammer(
                self._prev_open,
                self._prev_high,
                self._prev_low,
                self._prev_close,
            )
            green = close > open_
            entry = hammer and green and low > self._prev_low

        self._prev_open = open_
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if not trade:
            return None
        return entry, close, high, low

    @staticmethod
    def _is_hammer(open_: float, high: float, low: float, close: float) -> bool:
        body = abs(close - open_)
        candle_range = high - low
        if candle_range <= 0.0:
            return False
        lower_wick = open_ - low
        upper_wick = high - open_
        body_small = body <= candle_range * 0.3
        lower_long = lower_wick >= body * 2.0
        no_upper = upper_wick == 0.0 or high <= open_ * 1.01
        return close < open_ and body_small and lower_long and no_upper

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

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_open = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None

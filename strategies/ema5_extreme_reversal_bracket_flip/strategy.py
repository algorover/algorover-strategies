from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema5-extreme-reversal-bracket-flip"


class Ema5ExtremeReversalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 5
    reward_risk_multiple: PositiveFloat = 1.5
    max_trades_per_day: PositiveInt = 4
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema5ExtremeReversalBracketFlip(Strategy):
    """All-bar EMA enclosure extremes with breakout reversal brackets.

    FMZ index 5487 (Cross-Border-Short-Term-Breakthrough-Reversal-5EMA-Strategy.md).
    While every OHLC point stays above EMA5 track the session low; while all stay
    below track the session high. Enter long on close crossing above the prior
    tracked high, short on close crossing below the prior tracked low. Bracket
    stop uses the two-bar low/high at entry; take-profit uses Pine ``tpnew=1.5``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders (only when flat with nothing pending) go through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The existing structural
    stop / take-profit bracket is kept as the loss exit; a hit (or a position without a
    bracket, e.g. after a restart) cancels open orders and closes reduce-only through a
    persistent latch until the position is actually flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket exit latch.
    """

    def __init__(self, config: Ema5ExtremeReversalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._tracked_low: float | None = None
        self._prev_bar_low: float | None = None
        self._prev_bar_high: float | None = None
        self._tracked_high: float | None = None
        self._prev_tracked_low: float | None = None
        self._prev_tracked_high: float | None = None
        self._prev_close: float | None = None
        self._trade_day: int | None = None
        self._trade_count = 0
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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        flat = not is_long and not is_short
        if signals["long"] and self.config.allow_long and flat:
            self._set_brackets(close, stop=signals["long_stop"], long=True)
            self._enter(OrderSide.BUY, close)
            self._trade_count += 1
        elif signals["short"] and self.config.allow_short and flat:
            self._set_brackets(close, stop=signals["short_stop"], long=False)
            self._enter(OrderSide.SELL, close)
            self._trade_count += 1

    def _utc_day(self, bar: Bar) -> int:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.year * 10000 + ts.month * 100 + ts.day

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        day = self._utc_day(bar)
        if self._trade_day != day:
            self._trade_day = day
            self._trade_count = 0

        self._ema.update_raw(close)
        if not self._ema.initialized:
            self._prev_close = close
            return None

        ema = float(self._ema.value)
        all_above = close > ema and open_ > ema and low > ema and high > ema
        all_below = close < ema and open_ < ema and low < ema and high < ema
        if all_above:
            self._tracked_low = low
        if all_below:
            self._tracked_high = high

        prev_close = self._prev_close
        prev_tracked_low = self._prev_tracked_low
        prev_tracked_high = self._prev_tracked_high
        prev_bar_low = self._prev_bar_low
        prev_bar_high = self._prev_bar_high
        self._prev_close = close
        self._prev_tracked_low = self._tracked_low
        self._prev_tracked_high = self._tracked_high
        self._prev_bar_low = low
        self._prev_bar_high = high

        if not trade or prev_close is None:
            return None

        long_signal = (
            prev_tracked_high is not None
            and close > prev_tracked_high
            and self._trade_count < int(self.config.max_trades_per_day)
        )
        short_signal = (
            prev_tracked_low is not None
            and close < prev_tracked_low
            and self._trade_count < int(self.config.max_trades_per_day)
        )

        long_stop = float("nan")
        short_stop = float("nan")
        if long_signal and prev_bar_low is not None:
            long_stop = min(low, prev_bar_low)
            self._tracked_high = None
        if short_signal and prev_bar_high is not None:
            short_stop = max(high, prev_bar_high)
            self._tracked_low = None

        if not long_signal and not short_signal:
            return None
        return {
            "long": long_signal and long_stop == long_stop,
            "short": short_signal and short_stop == short_stop,
            "long_stop": long_stop,
            "short_stop": short_stop,
        }

    def _set_brackets(self, entry: float, *, stop: float, long: bool) -> None:
        rr = float(self.config.reward_risk_multiple)
        if long:
            self._stop_price = stop
            risk = entry - stop
            self._take_profit_price = entry + risk * rr
        else:
            self._stop_price = stop
            risk = stop - entry
            self._take_profit_price = entry - risk * rr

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

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            # A position without a bracket is unprotected: exit rather than hold it.
            return True
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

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
        self._exit_pending = False
        self._tracked_low = None
        self._tracked_high = None
        self._prev_tracked_low = None
        self._prev_tracked_high = None
        self._prev_bar_low = None
        self._prev_bar_high = None
        self._prev_close = None
        self._trade_day = None
        self._trade_count = 0
        self._clear_brackets()

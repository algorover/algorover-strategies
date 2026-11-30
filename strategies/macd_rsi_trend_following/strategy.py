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


def crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    return previous_a <= previous_b and a > b


def crossed_under(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    return previous_a >= previous_b and a < b


class _Macd:
    """Compute the Pine MACD line and signal line from EMA components."""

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


class _WilderRsi:
    """Compute RSI with Wilder smoothing, matching Pine's ta.rsi definition."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous_close: float | None = None
        self._gain_sum = 0.0
        self._loss_sum = 0.0
        self._changes = 0
        self._average_gain = 0.0
        self._average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self._gain_sum += gain
            self._loss_sum += loss
            self._changes += 1
            if self._changes < self._period:
                return
            self._average_gain = self._gain_sum / self._period
            self._average_loss = self._loss_sum / self._period
            self.initialized = True
        else:
            weight = self._period - 1
            self._average_gain = (self._average_gain * weight + gain) / self._period
            self._average_loss = (self._average_loss * weight + loss) / self._period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)


class _SignalState:
    """Advance all bar-dependent state and return entry and exit signals."""

    def __init__(
        self,
        macd_fast: int,
        macd_slow: int,
        macd_signal: int,
        rsi_period: int,
        rsi_overbought: float,
        rsi_oversold: float,
    ) -> None:
        self._macd = _Macd(macd_fast, macd_slow, macd_signal)
        self._rsi = _WilderRsi(rsi_period)
        self._rsi_overbought = rsi_overbought
        self._rsi_oversold = rsi_oversold
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._previous_open: float | None = None
        self._previous_close: float | None = None

    def update(self, open_price: float, close: float) -> tuple[bool, bool, bool, bool]:
        self._macd.update(close)
        self._rsi.update(close)

        long_entry = False
        short_entry = False
        long_exit = False
        short_exit = False
        if self._previous_open is not None and self._previous_close is not None:
            long_exit = crossed_over(self._previous_close, self._previous_open, close, open_price)
            short_exit = crossed_under(self._previous_close, self._previous_open, close, open_price)

        indicators_ready = (
            self._macd.initialized
            and self._rsi.initialized
            and self._previous_macd is not None
            and self._previous_signal is not None
            and self._previous_close is not None
        )
        if indicators_ready:
            price_changed = self._previous_close != close
            long_entry = (
                crossed_over(
                    self._previous_macd,
                    self._previous_signal,
                    self._macd.line,
                    self._macd.signal,
                )
                and self._rsi.value <= self._rsi_overbought
                and price_changed
            )
            short_entry = (
                crossed_under(
                    self._previous_macd,
                    self._previous_signal,
                    self._macd.line,
                    self._macd.signal,
                )
                and self._rsi.value >= self._rsi_oversold
                and price_changed
            )

        if self._macd.initialized:
            self._previous_macd = self._macd.line
            self._previous_signal = self._macd.signal
        self._previous_open = open_price
        self._previous_close = close
        return long_entry, short_entry, long_exit, short_exit


STRATEGY_SLUG = "macd-rsi-trend-following"


class MacdRsiTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 5
    macd_slow: PositiveInt = 13
    macd_signal: PositiveInt = 5
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000733596


class MacdRsiTrendFollowing(Strategy):
    """Trade daily MACD crosses filtered by RSI and candle-body transitions.

    The FMZ source uses fixed MACD periods 5, 13, and 5, RSI period 14,
    thresholds 70 and 30, and a fixed order size of one. Entries also require
    the close to differ from the previous close. A long is closed when the
    candle body crosses from non-bullish to bullish; a short uses the inverse.

    Strategy Refactor V3: the fixed one-unit order is replaced by the shared managed
    capital-fraction decision with the Runtime exposure snapshot; ``order_fraction``
    0.00061133 reproduces 1 HYPE at the 2026-05-22..2026-08-20 median daily close
    61.133 on 100000 USDT at leverage 1. A reversal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending. A position without a strategy position record
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MacdRsiTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought > 100.0:
            raise ValueError("rsi_overbought must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = self._new_signal_state()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_state(self) -> _SignalState:
        return _SignalState(
            int(self.config.macd_fast),
            int(self.config.macd_slow),
            int(self.config.macd_signal),
            int(self.config.rsi_period),
            float(self.config.rsi_overbought),
            float(self.config.rsi_oversold),
        )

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
        if signals is not None:
            self._trade(bar, signals)

    def _trade(self, bar: Bar, signals: tuple[bool, bool, bool, bool]) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_entry, short_entry, long_exit, short_exit = signals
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
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if is_long:
            if short_entry:
                # Close first; the short opens only once actually flat.
                self._deferred_entry = (OrderSide.SELL, close)
                self._flatten()
            elif long_exit:
                self._flatten()
        elif is_short:
            if long_entry:
                self._deferred_entry = (OrderSide.BUY, close)
                self._flatten()
            elif short_exit:
                self._flatten()
        elif long_entry and not long_exit:
            self._enter(OrderSide.BUY, close)
        elif short_entry and not short_exit:
            self._enter(OrderSide.SELL, close)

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
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        result = self._signals.update(bar.open.as_double(), bar.close.as_double())
        return result if trade else None

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._signals = self._new_signal_state()
        self._exit_pending = False
        self._deferred_entry = None

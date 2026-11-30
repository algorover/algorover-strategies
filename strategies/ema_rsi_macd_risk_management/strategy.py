from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    return previous_fast <= previous_slow and fast > slow


def _crossed_under(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    return previous_fast >= previous_slow and fast < slow


def _entry_signals(
    *,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    rsi: float,
    macd_line: float,
    signal_line: float,
) -> tuple[bool, bool]:
    """Return the source long and short confirmations for one completed bar."""
    long_signal = (
        _crossed_over(previous_fast, previous_slow, fast, slow)
        and rsi > 50.0
        and macd_line > signal_line
    )
    short_signal = (
        _crossed_under(previous_fast, previous_slow, fast, slow)
        and rsi < 50.0
        and macd_line < signal_line
    )
    return long_signal, short_signal


STRATEGY_SLUG = "ema-rsi-macd-risk-management"


class EmaRsiMacdRiskManagementConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_period: PositiveInt = 9
    ema_long_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class EmaRsiMacdRiskManagement(Strategy):
    """Daily EMA crossover strategy confirmed by RSI and MACD.

    The implementation preserves FMZ strategy 491508: EMA(9/21) crossovers
    require RSI confirmation around 50 and MACD line confirmation. Entries use
    the managed capital fraction (legacy ten percent of equity) and fixed 1% stop
    and 2% profit levels from the signal close. Opposite signals reverse the net
    position by closing reduce-only first and opening in ``on_position_closed``
    once the account is flat with no pending orders.

    A bracket breach closes reduce-only and latches (cancel open orders, keep closing)
    until actually flat with nothing pending. After a restart the brackets are rebuilt from
    the actual ``avg_px_open``; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit latch.
    """

    def __init__(self, config: EmaRsiMacdRiskManagementConfig) -> None:
        super().__init__(config)
        if config.ema_short_period >= config.ema_long_period:
            raise ValueError("ema_short_period must be less than ema_long_period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0 < config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be above 0 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_period))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_period))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_period))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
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
        long_signal, short_signal = signals
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        self._set_brackets(entry=close, long=side == OrderSide.BUY)
        self._enter(side, close)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        fast = float(self._ema_short.value)
        slow = float(self._ema_long.value)
        signal_line = float(self._macd_signal.value)
        rsi = float(self._rsi.value) * 100.0
        self._previous_fast = fast
        self._previous_slow = slow
        if not trade or previous_fast is None or previous_slow is None:
            return False, False
        return _entry_signals(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            fast=fast,
            slow=slow,
            rsi=rsi,
            macd_line=macd_line,
            signal_line=signal_line,
        )

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        profit_fraction = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - stop_fraction)
            self._take_profit_price = entry * (1.0 + profit_fraction)
        else:
            self._stop_price = entry * (1.0 + stop_fraction)
            self._take_profit_price = entry * (1.0 - profit_fraction)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded brackets (restart/external): rebuild them from the actual average fill.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True
            self._set_brackets(entry=entry, long=long)
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_short.reset()
        self._ema_long.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

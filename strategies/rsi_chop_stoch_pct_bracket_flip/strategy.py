from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log10

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _stoch_value(close: float, highs: tuple[float, ...], lows: tuple[float, ...]) -> float | None:
    if not highs:
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


STRATEGY_SLUG = "rsi-chop-stoch-pct-bracket-flip"


class RsiChopStochPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    chop_period: PositiveInt = 14
    stoch_k_period: PositiveInt = 14
    chop_threshold: PositiveFloat = 50.0
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    long_take_profit_pct: PositiveFloat = 1.0
    long_stop_loss_pct: PositiveFloat = 5.0
    short_take_profit_pct: PositiveFloat = 1.0
    short_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiChopStochPctBracketFlip(Strategy):
    """RSI extremes with CHOP trend filter, stoch momentum cross, and percent brackets.

    FMZ index 3920 (Multi-Indicator-Dynamic-Trend-Detection-and-Risk-Management-Trading-Strategy.md).
    Long when RSI below 30, CHOP below 50, and current stoch rises above prior bar stoch;
    short mirrored with RSI above 70. Brackets at 1% take-profit / 5% stop-loss from entry.
    Pine ``stoch[0]`` vs ``stoch[1]`` crossover (not smoothed %D). SMA input is plot-only.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. A bracket touch cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending. A position without armed
    brackets (restart) gets both brackets rebuilt from the actual average entry price; a
    net position without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket rebuild after restart and exit latch.
    Changelog 2026-08-18: allow opposite-signal flip while brackets armed (Pine
    ``na(longStopLevel)`` / ``na(shortStopLevel)`` only gates same-side re-entry).
    """

    def __init__(self, config: RsiChopStochPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_stop_loss_pct", "short_stop_loss_pct",
                     "long_take_profit_pct", "short_take_profit_pct"):
            if not 0.01 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._close_sma = SimpleMovingAverage(int(config.chop_period))
        self._highs: deque[float] = deque(maxlen=int(config.chop_period))
        self._lows: deque[float] = deque(maxlen=int(config.chop_period))
        self._stoch_highs: deque[float] = deque(maxlen=int(config.stoch_k_period))
        self._stoch_lows: deque[float] = deque(maxlen=int(config.stoch_k_period))
        self._prev_stoch: float | None = None
        self._prev_prev_stoch: float | None = None
        self._chop_value = 100.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._brackets_armed = False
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = False
        if in_position and not self._exit_pending:
            if not self._brackets_armed:
                exit_now = not self._rebuild_brackets(long=is_long)
            if self._brackets_armed and self._bracket_hit(long=is_long, high=high, low=low):
                exit_now = True
        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        side: OrderSide | None = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        entry = bar.close.as_double()
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, entry)
            self._clear_brackets()
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, entry)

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
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _rebuild_brackets(self, *, long: bool) -> bool:
        """Rebuild missing brackets from the actual average entry; False when impossible."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        self._set_brackets(entry=entry, long=long)
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._rsi.update_raw(close)
        self._close_sma.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        if not self._rsi.initialized or not self._close_sma.initialized:
            return None
        if len(self._highs) < int(self.config.chop_period):
            return None
        if len(self._stoch_highs) < int(self.config.stoch_k_period):
            return None
        high_range = max(self._highs) - min(self._lows)
        sma_close = float(self._close_sma.value)
        if sma_close > 0.0 and high_range > 0.0:
            self._chop_value = 100.0 * log10(high_range / sma_close) / log10(2.0)
        stoch = _stoch_value(close, tuple(self._stoch_highs), tuple(self._stoch_lows))
        if stoch is None:
            return None
        rsi = float(self._rsi.value) * 100.0
        stoch_cross_up = (
            self._prev_stoch is not None
            and self._prev_prev_stoch is not None
            and self._prev_stoch <= self._prev_prev_stoch
            and stoch > self._prev_stoch
        )
        stoch_cross_down = (
            self._prev_stoch is not None
            and self._prev_prev_stoch is not None
            and self._prev_stoch >= self._prev_prev_stoch
            and stoch < self._prev_stoch
        )
        chop_ok = self._chop_value < float(self.config.chop_threshold)
        long_sig = (
            trade
            and rsi < float(self.config.rsi_oversold)
            and chop_ok
            and stoch_cross_up
        )
        short_sig = (
            trade
            and rsi > float(self.config.rsi_overbought)
            and chop_ok
            and stoch_cross_down
        )
        self._prev_prev_stoch = self._prev_stoch
        self._prev_stoch = stoch
        if not trade:
            return False, False
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        if long:
            stop_frac = float(self.config.long_stop_loss_pct) / 100.0
            take_frac = float(self.config.long_take_profit_pct) / 100.0
            self._stop_price = entry * (1.0 - stop_frac)
            self._take_profit_price = entry * (1.0 + take_frac)
        else:
            stop_frac = float(self.config.short_stop_loss_pct) / 100.0
            take_frac = float(self.config.short_take_profit_pct) / 100.0
            self._stop_price = entry * (1.0 + stop_frac)
            self._take_profit_price = entry * (1.0 - take_frac)
        self._brackets_armed = True

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._brackets_armed = False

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
        self._set_brackets(entry=price, long=side == OrderSide.BUY)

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
        self._stoch_highs.clear()
        self._stoch_lows.clear()
        self._prev_stoch = self._prev_prev_stoch = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

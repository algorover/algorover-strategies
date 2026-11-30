from __future__ import annotations

from collections import deque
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


def ema20_state(
    *,
    high: float,
    low: float,
    previous_high: float,
    previous_low: float,
    ema: float,
    previous_close: float,
    previous: int,
) -> int:
    highest = max(high, previous_high)
    lowest = min(low, previous_low)
    reversal = lowest if lowest > ema or highest < ema else highest
    if reversal > previous_close:
        return -1
    if reversal < previous_close:
        return 1
    return previous


def bull_power_indicator_value(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    prev_close: float,
) -> float:
    if close < open_price:
        if prev_close < open_price:
            return max(high - prev_close, close - low)
        return max(high - open_price, close - low)
    if close > open_price:
        if prev_close > open_price:
            return high - low
        return max(open_price - prev_close, high - low)
    upper_wick = high - close
    lower_wick = close - low
    if upper_wick > lower_wick:
        if prev_close < open_price:
            return max(high - prev_close, close - low)
        return high - open_price
    if upper_wick < lower_wick:
        if prev_close > open_price:
            return high - low
        return max(open_price - close, high - low)
    if prev_close > open_price:
        return max(high - open_price, close - low)
    if prev_close < open_price:
        return max(open_price - close, high - low)
    return high - low


STRATEGY_SLUG = "ema20-bull-power-combo-flip"


class Ema20BullPowerComboFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    bull_power_sma_length: PositiveInt = 15
    sell_level: float = -15.0
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema20BullPowerComboFlip(Strategy):
    """2/20 EMA reversal combo with Bull Power SMA threshold filter.

    FMZ index 5576 (Quantitative-Dual-indicator-Strategy.md). Pine requires
    EMA20 sticky leg and Bull Power ``sma(value,15) > SellLevel`` to agree;
    flat with ``strategy.close_all`` when they disagree. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. StartTrade calendar gate omitted (always true in
    Pine backtest window).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A combo change to the opposite side closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a signal bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending; re-entry waits for the next combo change.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema20BullPowerComboFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_bar: Bar | None = None
        self._prev_close: float | None = None
        self._bp_values: deque[float] = deque(maxlen=int(config.bull_power_sma_length))
        self._ema_pos = 0
        self._desired = 0
        self._target_change: int | None = None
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
        self._target_change = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        self._advance(bar, trade=True)
        target = self._target_change
        self._target_change = None
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if target is None or self._has_pending():
            return
        self._rebalance(target, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        self._ema.update_raw(close)
        if self._prev_bar is not None and self._prev_close is not None and self._ema.initialized:
            prev_high = self._prev_bar.high.as_double()
            prev_low = self._prev_bar.low.as_double()
            self._ema_pos = ema20_state(
                high=high,
                low=low,
                previous_high=prev_high,
                previous_low=prev_low,
                ema=float(self._ema.value),
                previous_close=self._prev_close,
                previous=self._ema_pos,
            )

        if self._prev_close is not None:
            value = bull_power_indicator_value(
                open_price=open_price,
                high=high,
                low=low,
                close=close,
                prev_close=self._prev_close,
            )
            self._bp_values.append(value)

        self._prev_bar = bar
        self._prev_close = close

        if not self._ema.initialized or len(self._bp_values) < int(self.config.bull_power_sma_length):
            return None

        bp_sma = sum(self._bp_values) / len(self._bp_values)
        bp_pos = 1 if bp_sma > float(self.config.sell_level) else -1

        combined = 0
        if self._ema_pos == 1 and bp_pos == 1:
            combined = 1
        elif self._ema_pos == -1 and bp_pos == -1:
            combined = -1
        if self.config.trade_reverse and combined != 0:
            combined = -combined

        if combined == self._desired:
            return combined
        self._desired = combined
        if trade:
            self._target_change = combined
        return combined

    def _rebalance(self, desired: int, close: float, *, is_long: bool, is_short: bool) -> None:
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Added loss exit: ``stop_loss_pct`` from the actual average entry price."""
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
        self._ema.reset()
        self._prev_bar = None
        self._prev_close = None
        self._bp_values.clear()
        self._ema_pos = 0
        self._desired = 0
        self._target_change = None
        self._exit_pending = False
        self._deferred_entry = None

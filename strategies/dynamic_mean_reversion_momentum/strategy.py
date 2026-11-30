from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-mean-reversion-momentum"


def _entry_signal(
    close: float,
    lower: float,
    upper: float,
    rsi: float,
    oversold: float,
    overbought: float,
) -> OrderSide | None:
    """Return the strict Pine entry direction for one completed bar."""
    if close < lower and rsi < oversold:
        return OrderSide.BUY
    if close > upper and rsi > overbought:
        return OrderSide.SELL
    return None


class DynamicMeanReversionMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class DynamicMeanReversionMomentumStrategy(Strategy):
    """Mean-reversion entries with RSI confirmation and dynamic ATR exits.

    FMZ strategy 458145 enters long below the lower Bollinger band with RSI
    below the oversold threshold, and enters short above the upper band with
    RSI above the overbought threshold. Pine reissues both exit levels on every
    completed bar as the current close plus or minus two current ATR values.

    Managed runtime: every opening order is sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. A reversal closes the open side reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. A touched ATR level (or a net position without a strategy
    position record) latches a reduce-only exit, cancelling open orders, until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the balance-based
    ``notional_fraction``; close-then-open reversal; reduce-only exit latch.
    """

    def __init__(self, config: DynamicMeanReversionMomentumConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if float(config.atr_multiple) < 0.1:
            raise ValueError("atr_multiple must be at least 0.1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._previous_close: float | None = None
        self._gain_seed: deque[float] = deque(maxlen=int(config.rsi_length))
        self._loss_seed: deque[float] = deque(maxlen=int(config.rsi_length))
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._tr_seed: deque[float] = deque(maxlen=int(config.atr_length))
        self._atr: float | None = None
        self._side: OrderSide | None = None
        self._take_profit_price = 0.0
        self._stop_price = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snapshot = self._advance(bar)
        if snapshot is None:
            return
        close, lower, upper, rsi, atr = snapshot
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        # Existing Pine exit orders can fill during this bar before new levels are issued.
        if self._exit_pending or (
            in_position and (self._bracket_hit(bar) or not self._has_position_record())
        ):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if is_long:
            self._side = OrderSide.BUY
            self._refresh_brackets(close, atr)
        elif is_short:
            self._side = OrderSide.SELL
            self._refresh_brackets(close, atr)
        else:
            self._reset_bracket()

        signal = _entry_signal(
            close,
            lower,
            upper,
            rsi,
            float(self.config.rsi_oversold),
            float(self.config.rsi_overbought),
        )
        if signal is None or (signal == OrderSide.BUY and is_long) or (
            signal == OrderSide.SELL and is_short
        ):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (signal, close, atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_bracket()
            return
        self._enter(signal, close, atr)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, close, atr)

    def _has_position_record(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._reset_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> tuple[float, float, float, float, float] | None:
        """Advance Pine-compatible rolling state and return indicator values."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_close = self._previous_close
        self._closes.append(close)

        if previous_close is not None:
            change = close - previous_close
            self._update_rsi(max(change, 0.0), max(-change, 0.0))
        true_range = high - low if previous_close is None else max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        self._update_atr(true_range)
        self._previous_close = close

        bb_length = int(self.config.bb_length)
        if (
            len(self._closes) < bb_length
            or self._average_gain is None
            or self._average_loss is None
            or self._atr is None
        ):
            return None
        basis = sum(self._closes) / bb_length
        deviation = sqrt(sum((value - basis) ** 2 for value in self._closes) / bb_length)
        width = float(self.config.bb_mult) * deviation
        rsi = self._rsi_value()
        return close, basis - width, basis + width, rsi, self._atr

    def _update_rsi(self, gain: float, loss: float) -> None:
        length = int(self.config.rsi_length)
        if self._average_gain is None or self._average_loss is None:
            self._gain_seed.append(gain)
            self._loss_seed.append(loss)
            if len(self._gain_seed) == length:
                self._average_gain = sum(self._gain_seed) / length
                self._average_loss = sum(self._loss_seed) / length
            return
        self._average_gain = (self._average_gain * (length - 1) + gain) / length
        self._average_loss = (self._average_loss * (length - 1) + loss) / length

    def _update_atr(self, true_range: float) -> None:
        length = int(self.config.atr_length)
        if self._atr is None:
            self._tr_seed.append(true_range)
            if len(self._tr_seed) == length:
                self._atr = sum(self._tr_seed) / length
            return
        self._atr = (self._atr * (length - 1) + true_range) / length

    def _rsi_value(self) -> float:
        assert self._average_gain is not None
        assert self._average_loss is not None
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _refresh_brackets(self, close: float, atr: float) -> None:
        if self._side is None:
            return
        distance = float(self.config.atr_multiple) * atr
        if self._side == OrderSide.BUY:
            self._stop_price = close - distance
            self._take_profit_price = close + distance
        else:
            self._stop_price = close + distance
            self._take_profit_price = close - distance

    def _bracket_hit(self, bar: Bar) -> bool:
        if self._side is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._side == OrderSide.BUY:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._side = side
        self._refresh_brackets(close, atr)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_bracket(self) -> None:
        self._side = None
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._previous_close = None
        self._gain_seed.clear()
        self._loss_seed.clear()
        self._average_gain = None
        self._average_loss = None
        self._tr_seed.clear()
        self._atr = None
        self._reset_bracket()

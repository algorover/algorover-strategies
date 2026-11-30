from __future__ import annotations

from datetime import timedelta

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


STRATEGY_SLUG = "parabolic-sar-rsi-reversal"


class _ParabolicSarState:
    """Calculate the confirmed-bar Parabolic SAR used by Pine version 3."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.sar: float | None = None
        self.af = start
        self.next_bar_sar: float | None = None
        self._bar_index = -1
        self._previous_low = 0.0
        self._previous_high = 0.0
        self._previous_close = 0.0
        self._second_previous_low = 0.0
        self._second_previous_high = 0.0

    def update(self, high: float, low: float, close: float) -> float | None:
        """Advance one confirmed bar and return its SAR value when initialized."""
        self._bar_index += 1
        if self._bar_index == 0:
            self._previous_low = low
            self._previous_high = high
            self._previous_close = close
            return None

        first_trend_bar = False
        sar = self.next_bar_sar
        if self._bar_index == 1:
            if close > self._previous_close:
                self.uptrend = True
                self.ep = high
                previous_sar = self._previous_low
                previous_ep = high
            else:
                self.uptrend = False
                self.ep = low
                previous_sar = self._previous_high
                previous_ep = low
            first_trend_bar = True
            sar = previous_sar + self._start * (previous_ep - previous_sar)
        elif sar is not None:
            if self.uptrend and sar > low:
                first_trend_bar = True
                self.uptrend = False
                sar = max(self.ep if self.ep is not None else high, high)
                self.ep = low
                self.af = self._start
            elif not self.uptrend and sar < high:
                first_trend_bar = True
                self.uptrend = True
                sar = min(self.ep if self.ep is not None else low, low)
                self.ep = high
                self.af = self._start

        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend and high > self.ep:
                self.ep = high
                self.af = min(self.af + self._increment, self._maximum)
            elif not self.uptrend and low < self.ep:
                self.ep = low
                self.af = min(self.af + self._increment, self._maximum)

        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._previous_low)
                if self._bar_index > 1:
                    sar = min(sar, self._second_previous_low)
            else:
                sar = max(sar, self._previous_high)
                if self._bar_index > 1:
                    sar = max(sar, self._second_previous_high)

        self.sar = sar
        self.next_bar_sar = (
            sar + self.af * (self.ep - sar)
            if sar is not None and self.ep is not None
            else None
        )
        self._second_previous_low = self._previous_low
        self._second_previous_high = self._previous_high
        self._previous_low = low
        self._previous_high = high
        self._previous_close = close
        return sar

    def reset(self) -> None:
        self.__init__(self._start, self._increment, self._maximum)


def _cross_signal(
    previous_sar: float | None,
    previous_close: float | None,
    sar: float | None,
    close: float,
) -> OrderSide | None:
    """Return the FMZ entry side for a confirmed SAR and close crossover."""
    if previous_sar is None or previous_close is None or sar is None:
        return None
    if previous_sar >= previous_close and sar < close:
        return OrderSide.BUY
    if previous_sar <= previous_close and sar > close:
        return OrderSide.SELL
    return None


class ParabolicSarRsiReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 82
    rsi_oversold: PositiveInt = 21
    sar_start: PositiveFloat = 0.007
    sar_increment: PositiveFloat = 0.017
    sar_maximum: PositiveFloat = 0.24
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ParabolicSarRsiReversal(Strategy):
    """Reverse at confirmed close/SAR crossovers on the source two-hour bars.

    The FMZ source calculates RSI but comments out both RSI exit conditions, so
    its RSI settings are retained as source-compatible configuration only.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A close/SAR cross against an open position closes it reduce-only
    first and opens the new side only in ``on_position_closed`` once flat with nothing
    pending (the source reversed in one step). The source always holds a position and exits
    only on the opposite cross, so ``stop_loss_pct`` closes when a completed bar breaches
    that distance from the actual average entry (also after a restart); a net position
    without a strategy position record is closed. Risk exits latch until flat with nothing
    pending.
    """

    def __init__(self, config: ParabolicSarRsiReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.rsi_overbought > 100 or config.rsi_oversold > 100:
            raise ValueError("RSI levels must be less than or equal to 100")
        if config.sar_maximum < config.sar_start:
            raise ValueError("sar_maximum must be greater than or equal to sar_start")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _ParabolicSarState(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._previous_sar: float | None = None
        self._previous_close: float | None = None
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
        side = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return

        close = bar.close.as_double()
        if side == OrderSide.BUY and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif side == OrderSide.SELL and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        """Update the SAR and return the confirmed close/SAR cross side."""
        close = bar.close.as_double()
        sar = self._sar.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        side = _cross_signal(self._previous_sar, self._previous_close, sar, close)
        self._previous_sar = sar
        self._previous_close = close
        return side if trade else None

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
        self._sar.reset()
        self._previous_sar = None
        self._previous_close = None
        self._exit_pending = False
        self._deferred_entry = None

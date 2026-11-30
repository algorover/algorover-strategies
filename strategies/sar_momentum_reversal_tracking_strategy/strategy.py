from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "sar-momentum-reversal-tracking-strategy"


class _SarState:
    """Replicate the Pine SAR state and expose the following bar's stop."""

    def __init__(self, initial: float, step: float, cap: float) -> None:
        self._initial = initial
        self._step = step
        self._cap = cap
        self.is_uptrend = True
        self.extremum: float | None = None
        self.sar_value: float | None = None
        self.accelerator = initial
        self.future_sar: float | None = None
        self._bar_index = -1
        self._previous_low = 0.0
        self._previous_high = 0.0
        self._previous_close = 0.0
        self._second_previous_low = 0.0
        self._second_previous_high = 0.0

    def update(self, high: float, low: float, close: float) -> tuple[bool, float | None]:
        """Advance one confirmed bar and return readiness and the next stop."""
        self._bar_index += 1
        if self._bar_index == 0:
            self._previous_low = low
            self._previous_high = high
            self._previous_close = close
            return False, None

        is_new_trend_bar = False
        sar_value = self.future_sar
        if self._bar_index == 1:
            if close > self._previous_close:
                self.is_uptrend = True
                self.extremum = high
                past_sar = self._previous_low
                past_extremum = high
            else:
                self.is_uptrend = False
                self.extremum = low
                past_sar = self._previous_high
                past_extremum = low
            is_new_trend_bar = True
            sar_value = past_sar + self._initial * (past_extremum - past_sar)
        elif sar_value is not None:
            if self.is_uptrend and sar_value > low:
                is_new_trend_bar = True
                self.is_uptrend = False
                sar_value = max(self.extremum if self.extremum is not None else high, high)
                self.extremum = low
                self.accelerator = self._initial
            elif not self.is_uptrend and sar_value < high:
                is_new_trend_bar = True
                self.is_uptrend = True
                sar_value = min(self.extremum if self.extremum is not None else low, low)
                self.extremum = high
                self.accelerator = self._initial

        if not is_new_trend_bar and sar_value is not None and self.extremum is not None:
            if self.is_uptrend and high > self.extremum:
                self.extremum = high
                self.accelerator = min(self.accelerator + self._step, self._cap)
            elif not self.is_uptrend and low < self.extremum:
                self.extremum = low
                self.accelerator = min(self.accelerator + self._step, self._cap)

        if sar_value is not None:
            if self.is_uptrend:
                sar_value = min(sar_value, self._previous_low)
                if self._bar_index > 1:
                    sar_value = min(sar_value, self._second_previous_low)
            else:
                sar_value = max(sar_value, self._previous_high)
                if self._bar_index > 1:
                    sar_value = max(sar_value, self._second_previous_high)

        self.sar_value = sar_value
        self.future_sar = (
            sar_value + self.accelerator * (self.extremum - sar_value)
            if sar_value is not None and self.extremum is not None
            else None
        )
        self._second_previous_low = self._previous_low
        self._second_previous_high = self._previous_high
        self._previous_low = low
        self._previous_high = high
        self._previous_close = close
        return self.future_sar is not None, self.future_sar

    def reset(self) -> None:
        self.__init__(self._initial, self._step, self._cap)


class SarMomentumReversalTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial: PositiveFloat = 0.02
    step: PositiveFloat = 0.02
    cap: PositiveFloat = 0.2
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00075


class SarMomentumReversalTracking(Strategy):
    """Reverse through the opposite SAR stop after each confirmed bar.

    The implementation preserves Pine's unusual direction: an uptrend arms a
    sell stop, while a downtrend arms a buy stop. There is no separate stop-loss
    or take-profit; the next triggered opposite entry controls the lifecycle.

    Strategy Refactor V3: the source fixed ``order_quantity`` (1 HYPE) is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` 0.000611 maps 1 HYPE at the benchmark-window median close
    (61.133 USDT) onto 100000 initial capital at leverage 1. A triggered stop against an
    open position closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. V3 adds ``stop_loss_pct`` from
    the actual average entry (also after a restart) as a backstop; a net position without
    a strategy position record is closed. Risk exits cancel open orders and latch
    reduce-only closes until actually flat with nothing pending (no entry on that path).
    """

    def __init__(self, config: SarMomentumReversalTrackingConfig) -> None:
        super().__init__(config)
        if config.cap < config.initial:
            raise ValueError("cap must be greater than or equal to initial")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _SarState(float(config.initial), float(config.step), float(config.cap))
        self._armed_side: OrderSide | None = None
        self._armed_stop: float | None = None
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                # Keep the SAR state and armed stop current; no entry on the exit path.
                self._advance(bar, trade=False)
                return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        # A stop armed at the prior close can first be touched by this bar.
        if trade and self._armed_side is not None and self._armed_stop is not None:
            if not self._has_pending() and self._stop_touched(self._armed_side, high, low):
                self._reverse(self._armed_side, close)

        ready, next_stop = self._sar.update(high, low, close)
        if ready and next_stop is not None:
            self._armed_side = OrderSide.SELL if self._sar.is_uptrend else OrderSide.BUY
            self._armed_stop = next_stop

    def _stop_touched(self, side: OrderSide, high: float, low: float) -> bool:
        assert self._armed_stop is not None
        return high >= self._armed_stop if side == OrderSide.BUY else low <= self._armed_stop

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side first; open the new side only once flat."""
        if side == OrderSide.BUY:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._flip(OrderSide.BUY, price)
            elif not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, price)
        else:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._flip(OrderSide.SELL, price)
            elif not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sar.reset()
        self._armed_side = None
        self._armed_stop = None
        self._exit_pending = False
        self._deferred_entry = None

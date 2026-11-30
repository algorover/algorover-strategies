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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fractal-breakout-momentum"


def take_profit_reached(
    *,
    high: float,
    low: float,
    target: float | None,
    position_side: str | None,
) -> bool:
    """Return whether a completed bar crossed the active profit target."""
    if target is None:
        return False
    return (position_side == "LONG" and high >= target) or (
        position_side == "SHORT" and low <= target
    )


class FractalSignalState:
    """Track confirmed three-bar fractals and calculate the latest signal."""

    def __init__(self) -> None:
        self._bars: deque[tuple[float, float]] = deque(maxlen=3)
        self.last_bottom_fractal: float | None = None
        self.last_top_fractal: float | None = None

    def advance(
        self,
        *,
        high: float,
        low: float,
        close: float,
        trigger_distance: float,
    ) -> dict[str, float | str | None]:
        """Return signal and trigger prices after incorporating one completed bar."""
        self._bars.append((high, low))
        if len(self._bars) == 3:
            left, middle, right = self._bars
            if middle[1] < left[1] and middle[1] < right[1]:
                self.last_bottom_fractal = middle[1]
            if middle[0] > left[0] and middle[0] > right[0]:
                self.last_top_fractal = middle[0]

        bottom_trigger = (
            None
            if self.last_bottom_fractal is None
            else self.last_bottom_fractal + trigger_distance
        )
        top_trigger = (
            None
            if self.last_top_fractal is None
            else self.last_top_fractal - trigger_distance
        )

        signal: str | None = None
        if bottom_trigger is not None and close <= bottom_trigger:
            signal = "LONG"
        # Pine evaluates this block after the long block, so short wins on overlap.
        if top_trigger is not None and close >= top_trigger:
            signal = "SHORT"
        return {
            "signal": signal,
            "bottom_trigger": bottom_trigger,
            "top_trigger": top_trigger,
        }

    def reset(self) -> None:
        self._bars.clear()
        self.last_bottom_fractal = None
        self.last_top_fractal = None


class FractalBreakoutMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trigger_pips: PositiveInt = 107
    take_profit_pips: PositiveInt = 107
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class FractalBreakoutMomentum(Strategy):
    """Trade the latest confirmed fractal levels with a fixed profit target.

    The port follows FMZ strategy 474706 exactly where the executable Pine code
    differs from its prose: a long signal uses ``close <= bottom trigger`` and a
    short signal uses ``close >= top trigger``. One pip is ten instrument ticks.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1.0 ETH size maps to ``order_fraction``
    from the benchmark-window median close). An opposite signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) is measured from the actual average entry price (``avg_px_open``) on completed
    bars, so it is rebuilt after a restart; a hit cancels open orders and latches
    reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FractalBreakoutMomentumConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = FractalSignalState()
        self._take_profit_price: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # The fractal state advances exactly once per bar on every path.
        result = self._advance(bar)
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=is_long)):
            self._take_profit_price = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._take_profit_reached(bar=bar, is_long=is_long, is_short=is_short):
            if not self._has_pending():
                self.close_all_positions(trade_id, reduce_only=True)
            self._take_profit_price = None
            return

        if self._has_pending():
            return
        signal = result["signal"]
        pip_value = self.instrument.price_increment.as_double() * 10.0
        profit_distance = int(self.config.take_profit_pips) * pip_value
        close = bar.close.as_double()

        if signal == "LONG":
            trigger = result["bottom_trigger"]
            assert isinstance(trigger, float)
            self._take_profit_price = trigger + profit_distance
            if is_short:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif signal == "SHORT":
            trigger = result["top_trigger"]
            assert isinstance(trigger, float)
            self._take_profit_price = trigger - profit_distance
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_short:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - sl)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + sl)

    def _advance(self, bar: Bar) -> dict[str, float | str | None]:
        assert self.instrument is not None
        trigger_distance = (
            int(self.config.trigger_pips)
            * self.instrument.price_increment.as_double()
            * 10.0
        )
        return self._signals.advance(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            trigger_distance=trigger_distance,
        )

    def _take_profit_reached(self, *, bar: Bar, is_long: bool, is_short: bool) -> bool:
        position_side = "LONG" if is_long else ("SHORT" if is_short else None)
        return take_profit_reached(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            target=self._take_profit_price,
            position_side=position_side,
        )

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
        self._signals.reset()
        self._take_profit_price = None
        self._exit_pending = False
        self._deferred_entry = None

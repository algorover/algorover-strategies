"""FMZ SMA and Ichimoku state strategy evaluated on completed bars."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class SignalState:
    """Trading conditions produced for one completed source bar."""

    enter_long: bool
    enter_short: bool
    close_long: bool
    close_short: bool


def _midpoint(values_high: Sequence[float], values_low: Sequence[float], period: int) -> float:
    """Return the Donchian midpoint for the trailing window."""
    return (max(values_high[-period:]) + min(values_low[-period:])) / 2.0


def sma_ichimoku_state(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    ohlc4_values: Sequence[float],
    conversion_period: int,
    base_period: int,
    lagging_span_2_period: int,
    displacement: int,
    sma_long_period: int,
    sma_short_period: int,
) -> SignalState | None:
    """Return the four FMZ conditions, or ``None`` during indicator warm-up.

    The source calculates both SMAs from ``ohlc4[1]``. Its displacement input
    affects plots only, so it is accepted for configuration fidelity but does
    not alter trading conditions.
    """
    del displacement
    required = max(
        conversion_period,
        base_period,
        lagging_span_2_period,
        sma_long_period + 1,
        sma_short_period + 1,
        2,
    )
    if (
        len(highs) < required
        or len(lows) < required
        or len(ohlc4_values) < required
    ):
        return None

    conversion_line = _midpoint(highs, lows, conversion_period)
    base_line = _midpoint(highs, lows, base_period)
    lead_line_1 = (conversion_line + base_line) / 2.0
    lead_line_2 = _midpoint(highs, lows, lagging_span_2_period)

    prior_values = ohlc4_values[:-1]
    sma_long = sum(prior_values[-sma_long_period:]) / sma_long_period
    sma_short = sum(prior_values[-sma_short_period:]) / sma_short_period
    current = ohlc4_values[-1]
    previous = ohlc4_values[-2]

    return SignalState(
        enter_long=current > previous and lead_line_1 > lead_line_2 and sma_short > sma_long,
        enter_short=current < previous and lead_line_1 < lead_line_2 and sma_short < sma_long,
        close_long=current < ohlc4_values[-1 - sma_long_period] and current < previous,
        close_short=current > ohlc4_values[-1 - sma_long_period] and current > previous,
    )


STRATEGY_SLUG = "sma-ichimoku-crossover"


class SmaIchimokuCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_2_period: PositiveInt = 52
    displacement: PositiveInt = 26
    sma_long_period: PositiveInt = 21
    sma_short_period: PositiveInt = 19
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SmaIchimokuCrossoverStrategy(Strategy):
    """Trade the source state conditions; V3 adds a percent stop from the actual average entry."""

    def __init__(self, config: SmaIchimokuCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        history_size = max(
            config.conversion_period,
            config.base_period,
            config.lagging_span_2_period,
            config.sma_long_period + 1,
            config.sma_short_period + 1,
        )
        self._bars: deque[Bar] = deque(maxlen=history_size)
        self._last_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        self._last_price = bar.close.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        state = self._state()
        if state is not None:
            self._apply_state(state, is_long=is_long, is_short=is_short)

    def _state(self) -> SignalState | None:
        return sma_ichimoku_state(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            ohlc4_values=[
                (
                    item.open.as_double()
                    + item.high.as_double()
                    + item.low.as_double()
                    + item.close.as_double()
                )
                / 4.0
                for item in self._bars
            ],
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            lagging_span_2_period=self.config.lagging_span_2_period,
            displacement=self.config.displacement,
            sma_long_period=self.config.sma_long_period,
            sma_short_period=self.config.sma_short_period,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _apply_state(self, state: SignalState, *, is_long: bool, is_short: bool) -> None:
        desired_side: OrderSide | None = None
        if state.enter_long:
            desired_side = OrderSide.BUY
        elif state.enter_short:
            desired_side = OrderSide.SELL

        opposite_entry = (is_long and desired_side == OrderSide.SELL) or (
            is_short and desired_side == OrderSide.BUY
        )
        source_close = (is_long and state.close_long) or (
            is_short and state.close_short
        )
        price = float(self._last_price)
        if opposite_entry:
            self._flip_or_enter(desired_side, price, opposite_open=True)
        elif source_close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and not is_short and desired_side is not None:
            self._enter(desired_side, price)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _enter(self, side: OrderSide, price: float) -> None:
        if self.instrument is None:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._deferred_entry = None
        self._exit_pending = False
        self._last_price = None

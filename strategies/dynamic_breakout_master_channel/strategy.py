from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-breakout-master-channel"


def _breakout_signals(
    previous_close: float | None,
    close: float,
    zones: list[tuple[float, float]],
) -> tuple[bool, bool]:
    """Return resistance and support break flags for the current close."""
    if previous_close is None:
        return False, False
    if any(bottom <= close <= top for top, bottom in zones):
        return False, False
    resistance_broken = any(previous_close <= top and close > top for top, _ in zones)
    support_broken = any(previous_close >= bottom and close < bottom for _, bottom in zones)
    return resistance_broken, support_broken


class _DynamicChannelState:
    """Maintain confirmed pivots and rebuild ranked price zones on pivot events."""

    def __init__(
        self,
        *,
        pivot_period: int,
        data_source: str,
        channel_width_pct: float,
        min_strength: int,
        max_zones: int,
        lookback_period: int,
    ) -> None:
        self.pivot_period = pivot_period
        self.data_source = data_source
        self.channel_width_pct = channel_width_pct
        self.min_strength = min_strength
        self.max_zones = max_zones
        self.lookback_period = lookback_period
        history_size = max(300, lookback_period + 1, pivot_period * 2 + 1)
        self._opens: deque[float] = deque(maxlen=history_size)
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._pivot_values: list[float] = []
        self._pivot_positions: list[int] = []
        self._zones: list[tuple[float, float]] = []
        self._bar_index = -1
        self._previous_close: float | None = None

    @property
    def zones(self) -> list[tuple[float, float]]:
        """Return a copy of the currently active zones in strength order."""
        return list(self._zones)

    def update(self, bar: Bar) -> tuple[bool, bool, float]:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._bar_index += 1
        self._opens.append(open_price)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        pivot_high, pivot_low = self._confirmed_pivots()
        if pivot_high is not None or pivot_low is not None:
            # Pine selects the high pivot when both pivot types confirm together.
            self._pivot_values.insert(0, pivot_high if pivot_high is not None else pivot_low)
            self._pivot_positions.insert(0, self._bar_index)
            while (
                self._pivot_positions
                and self._bar_index - self._pivot_positions[-1] > self.lookback_period
            ):
                self._pivot_positions.pop()
                self._pivot_values.pop()
            self._zones = self._rank_zones()

        signals = _breakout_signals(self._previous_close, close, self._zones)
        self._previous_close = close
        return signals[0], signals[1], close

    def _confirmed_pivots(self) -> tuple[float | None, float | None]:
        window = self.pivot_period * 2 + 1
        if len(self._highs) < window:
            return None, None
        if self.data_source == "High/Low":
            high_values = list(self._highs)[-window:]
            low_values = list(self._lows)[-window:]
        else:
            opens = list(self._opens)[-window:]
            closes = list(self._closes)[-window:]
            high_values = [max(o, c) for o, c in zip(opens, closes)]
            low_values = [min(o, c) for o, c in zip(opens, closes)]
        center = self.pivot_period
        pivot_high = high_values[center] if high_values[center] == max(high_values) else None
        pivot_low = low_values[center] if low_values[center] == min(low_values) else None
        return pivot_high, pivot_low

    def _rank_zones(self) -> list[tuple[float, float]]:
        if not self._pivot_values:
            return []
        highs = list(self._highs)
        lows = list(self._lows)
        max_width = (
            max(highs[-300:]) - min(lows[-300:])
        ) * self.channel_width_pct / 100.0
        candidates: list[list[float]] = []
        for base in self._pivot_values:
            top = bottom = base
            strength = 0.0
            for level in self._pivot_values:
                gap = top - level if level <= top else level - bottom
                if gap <= max_width:
                    if level <= top:
                        bottom = min(bottom, level)
                    else:
                        top = max(top, level)
                    strength += 20.0
            boost = sum(
                1
                for high, low in zip(
                    highs[-(self.lookback_period + 1) :],
                    lows[-(self.lookback_period + 1) :],
                )
                if bottom <= high <= top or bottom <= low <= top
            )
            candidates.append([strength + boost, top, bottom])

        selected: list[tuple[float, float]] = []
        for _ in range(min(10, len(candidates))):
            eligible = [
                (index, candidate)
                for index, candidate in enumerate(candidates)
                if candidate[0] >= self.min_strength * 20
            ]
            if not eligible:
                break
            index, strongest = max(eligible, key=lambda item: item[1][0])
            _, top, bottom = strongest
            selected.append((top, bottom))
            candidates[index][0] = -1.0
            for candidate in candidates:
                if bottom <= candidate[1] <= top or bottom <= candidate[2] <= top:
                    candidate[0] = -1.0
        return selected[: self.max_zones]

    def reset(self) -> None:
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._pivot_values.clear()
        self._pivot_positions.clear()
        self._zones.clear()
        self._bar_index = -1
        self._previous_close = None


class DynamicBreakoutMasterChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 10
    data_source: str = "High/Low"
    channel_width_pct: PositiveFloat = 5.0
    min_strength: PositiveInt = 1
    max_zones: PositiveInt = 6
    lookback_period: PositiveInt = 290
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 310
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicBreakoutMasterChannel(Strategy):
    """Trade both directions when price closes outside a ranked pivot zone.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite breakout closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Conflicting long and short breakouts on one bar are ignored.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicBreakoutMasterChannelConfig) -> None:
        super().__init__(config)
        if not 4 <= config.pivot_period <= 30:
            raise ValueError("pivot_period must be between 4 and 30")
        if config.data_source not in {"High/Low", "Close/Open"}:
            raise ValueError("data_source must be High/Low or Close/Open")
        if not 1.0 <= config.channel_width_pct <= 8.0:
            raise ValueError("channel_width_pct must be between 1 and 8")
        if not 1 <= config.max_zones <= 10:
            raise ValueError("max_zones must be between 1 and 10")
        if not 100 <= config.lookback_period <= 400:
            raise ValueError("lookback_period must be between 100 and 400")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _DynamicChannelState(
            pivot_period=int(config.pivot_period),
            data_source=config.data_source,
            channel_width_pct=float(config.channel_width_pct),
            min_strength=int(config.min_strength),
            max_zones=int(config.max_zones),
            lookback_period=int(config.lookback_period),
        )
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
            self._state.update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal, close = self._state.update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if long_signal == short_signal or self._has_pending():
            return
        side = OrderSide.BUY if long_signal else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        self._exit_pending = False
        self._deferred_entry = None
        self._state.reset()

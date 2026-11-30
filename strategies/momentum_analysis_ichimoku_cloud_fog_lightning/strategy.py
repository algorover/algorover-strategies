"""FMZ Ichimoku scalping strategy evaluated on completed hourly bars."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence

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


STRATEGY_SLUG = "momentum-analysis-ichimoku-cloud-fog-lightning"


def _sma(values: Sequence[float], end_index: int, period: int) -> float:
    """Return the simple moving average ending at ``end_index``."""
    start_index = end_index - period + 1
    return sum(values[start_index : end_index + 1]) / period


@dataclass(frozen=True)
class IchimokuActions:
    """Represent the four independent PineScript conditions for one bar."""

    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


def ichimoku_actions(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    conversion_period: int,
    base_period: int,
    lagging_span_2_period: int,
    displacement: int,
) -> IchimokuActions:
    """Return the source entry and exit conditions for the latest bar.

    The FMZ source names these values Ichimoku lines, but calculates each line
    as an SMA of HL2. The plotted forward offset is read back with PineScript's
    history operator, so the cloud comparisons use values from exactly
    ``displacement`` completed bars earlier.
    """
    required = max(
        conversion_period + 1,
        base_period + 1,
        lagging_span_2_period + displacement,
        base_period + displacement,
    )
    if len(highs) < required or len(lows) < required or len(closes) < required:
        return IchimokuActions()

    hl2 = [(high + low) / 2.0 for high, low in zip(highs, lows)]
    current_index = len(closes) - 1
    previous_index = current_index - 1
    cloud_index = current_index - displacement

    conversion = _sma(hl2, current_index, conversion_period)
    previous_conversion = _sma(hl2, previous_index, conversion_period)
    base = _sma(hl2, current_index, base_period)
    previous_base = _sma(hl2, previous_index, base_period)
    cloud_conversion = _sma(hl2, cloud_index, conversion_period)
    cloud_base = _sma(hl2, cloud_index, base_period)
    span_a = (cloud_conversion + cloud_base) / 2.0
    span_b = _sma(hl2, cloud_index, lagging_span_2_period)

    cross_over = previous_conversion <= previous_base and conversion > base
    cross_under = previous_conversion >= previous_base and conversion < base
    close = closes[current_index]
    return IchimokuActions(
        enter_long=cross_over and close > span_a and close > span_b,
        exit_long=cross_under or close < span_a,
        enter_short=cross_under and close < span_a and close < span_b,
        exit_short=cross_over or close > span_a,
    )


class MomentumAnalysisIchimokuCloudFogLightningStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_2_period: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_percent: PositiveFloat = 1.5
    take_profit_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumAnalysisIchimokuCloudFogLightningStrategy(Strategy):
    """Trade the FMZ crossover and displaced-cloud conditions.

    Long risk levels are evaluated from completed-bar extremes. The source
    applies the same long-oriented formulas to shorts, placing both short exit
    prices on the wrong side of the market. This implementation preserves that
    behavior by closing a short on the first completed bar after its fill.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 1.0
    account-balance notional fraction). A reversal closes reduce-only first and opens in
    ``on_position_closed`` only once flat with nothing pending. After a restart the risk
    basis is rebuilt from the actual ``avg_px_open``; a net position without a strategy
    position record is closed. Risk exits latch (cancel orders, reduce-only close) until
    flat with nothing pending.
    """

    def __init__(
        self,
        config: MomentumAnalysisIchimokuCloudFogLightningStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        history_size = max(
            config.conversion_period + 1,
            config.base_period + 1,
            config.lagging_span_2_period + config.displacement,
            config.base_period + config.displacement,
        )
        self._bars: deque[Bar] = deque(maxlen=history_size)
        self._pending_side: OrderSide | None = None
        self._entry_price: float | None = None
        self._last_price: float | None = None
        self._short_open_bar_seen = False
        self._exit_pending = False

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
        # A queued reversal belongs to the bar that produced it only.
        self._pending_side = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._entry_price is None:
            self._rebuild_entry_price()
        risk_hit = in_position and (
            self._entry_price is None or self._risk_exit_triggered(bar)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
        if self._has_active_orders():
            return

        actions = self._actions()
        if actions.enter_long:
            self._enter_or_reverse(OrderSide.BUY)
        elif actions.exit_long and self.portfolio.is_net_long(self.config.instrument_id):
            self._pending_side = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        if actions.enter_short:
            self._enter_or_reverse(OrderSide.SELL)
        elif actions.exit_short and self.portfolio.is_net_short(self.config.instrument_id):
            self._pending_side = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _actions(self) -> IchimokuActions:
        return ichimoku_actions(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            closes=[item.close.as_double() for item in self._bars],
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            lagging_span_2_period=self.config.lagging_span_2_period,
            displacement=self.config.displacement,
        )

    def _rebuild_entry_price(self) -> None:
        """Restart: recover the risk basis from the actual average entry, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions and float(positions[0].avg_px_open) > 0.0:
            self._entry_price = float(positions[0].avg_px_open)

    def _has_active_orders(self) -> bool:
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

    def _risk_exit_triggered(self, bar: Bar) -> bool:
        if self._entry_price is None:
            return False
        if self.portfolio.is_net_short(self.config.instrument_id):
            if not self._short_open_bar_seen:
                self._short_open_bar_seen = True
                return False
            return True
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return False
        stop_hit = bar.low.as_double() * 100.0 <= self._entry_price * (
            100.0 - self.config.stop_loss_percent
        )
        take_profit_hit = bar.high.as_double() * 100.0 >= self._entry_price * (
            100.0 + self.config.take_profit_percent
        )
        return stop_hit or take_profit_hit

    def _enter_or_reverse(self, side: OrderSide) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        opposite_open = is_short if side == OrderSide.BUY else is_long
        same_side_open = is_long if side == OrderSide.BUY else is_short
        if opposite_open:
            self._pending_side = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not same_side_open and self._last_price is not None:
            self._enter(side, self._last_price)

    def on_position_opened(self, event) -> None:
        """Capture the actual fill basis used by the source risk formulas."""
        self._entry_price = float(event.avg_px_open)
        self._short_open_bar_seen = False

    def on_position_changed(self, event) -> None:
        """Refresh the risk basis if an execution changes average entry price."""
        self._entry_price = float(event.avg_px_open)

    def on_position_closed(self, event) -> None:
        """Submit a queued reversal after the reduce-only close completes."""
        self._entry_price = None
        self._short_open_bar_seen = False
        if self._pending_side is None or self._last_price is None:
            return
        side = self._pending_side
        self._pending_side = None
        if self._exit_pending or not self._is_flat() or self._has_active_orders():
            return
        self._enter(side, self._last_price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(self.config.instrument_id, side, quantity))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_active_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._pending_side = None
        self._entry_price = None
        self._last_price = None
        self._short_open_bar_seen = False
        self._exit_pending = False

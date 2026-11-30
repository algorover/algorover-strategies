"""Magic Channel price action signals on completed two-hour bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "magic-channel-price-action"


def channel_midpoint(highs: list[float], lows: list[float], period: int) -> float:
    """Return the midpoint of the highest high and lowest low in a trailing window."""
    if period < 1 or len(highs) < period or len(lows) < period:
        raise ValueError("the channel window does not contain enough values")
    return (max(highs[-period:]) + min(lows[-period:])) / 2.0


def magic_channel_signal(
    *,
    close: float,
    previous_close: float,
    base_line: float,
    previous_base_line: float,
    displaced_lead_1: float,
    displaced_lead_2: float,
) -> str | None:
    """Return the PineScript direction after applying its crossover conditions."""
    crossed_above = close > base_line and previous_close <= previous_base_line
    crossed_below = close < base_line and previous_close >= previous_base_line
    if close > displaced_lead_2 and displaced_lead_1 > displaced_lead_2 and crossed_above:
        return "LONG"
    if close < displaced_lead_1 and displaced_lead_1 < displaced_lead_2 and crossed_below:
        return "SHORT"
    return None


def protective_prices(
    *, close: float, is_long: bool, stop_loss_percent: float, take_profit_percent: float
) -> tuple[float, float]:
    """Return the stop and take-profit prices refreshed from a completed close."""
    stop_fraction = stop_loss_percent / 100.0
    profit_fraction = take_profit_percent / 100.0
    if is_long:
        return close * (1.0 - stop_fraction), close * (1.0 + profit_fraction)
    return close * (1.0 + stop_fraction), close * (1.0 - profit_fraction)


class MagicChannelPriceActionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs with managed entry sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 5
    base_period: PositiveInt = 51
    lagging_span_period: PositiveInt = 68
    displacement: PositiveInt = 21
    stop_loss_percent: PositiveFloat = 0.1
    take_profit_percent: PositiveFloat = 0.1
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class MagicChannelPriceAction(Strategy):
    """Trade displaced Magic Channel crossovers with dynamically refreshed exits.

    The protective levels active during a bar come from the preceding completed
    bar's close. This mirrors the source strategy, which reissues its stop and
    limit prices after each bar while a position remains open.

    Managed runtime contract: the bracket entry is sized only through the shared
    capital-fraction decision with the Runtime exposure snapshot (legacy fixed
    1 HYPE mapped to ``order_fraction``); its stop and take-profit children are
    reduce-only. Refreshed protective orders use the actual position quantity. A
    reversal cancels orders and closes reduce-only first, deferring the new bracket
    entry until ``on_position_closed`` proves the account flat with no pending
    orders. Because the refreshed levels are re-anchored to every close, the added
    ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches the
    percentage from the actual average entry (``avg_px_open``), then latches (cancel
    open orders, keep closing) until flat with nothing pending. A net position without
    a strategy position record (restart) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, actual-quantity protective refresh, avg_px_open stop and exit latch.
    """

    def __init__(self, config: MagicChannelPriceActionConfig) -> None:
        super().__init__(config)
        if config.conversion_period > 20:
            raise ValueError("conversion_period must not exceed the FMZ maximum of 20")
        if config.base_period > 100 or config.lagging_span_period > 100:
            raise ValueError("channel periods must not exceed the FMZ maximum of 100")
        if config.displacement > 30:
            raise ValueError("displacement must not exceed the FMZ maximum of 30")
        if not 0.01 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.01 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        maximum_period = max(config.conversion_period, config.base_period, config.lagging_span_period)
        self._highs: deque[float] = deque(maxlen=maximum_period)
        self._lows: deque[float] = deque(maxlen=maximum_period)
        self._channel_points: deque[tuple[float, float]] = deque(maxlen=config.displacement + 1)
        self._previous_close: float | None = None
        self._previous_base_line: float | None = None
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
            base_line, _, _ = self._update_channel(data)
            if base_line is not None:
                self._previous_close = data.close.as_double()
                self._previous_base_line = base_line

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        base_line, displaced_lead_1, displaced_lead_2 = self._update_channel(bar)
        ready = base_line is not None and displaced_lead_1 is not None and displaced_lead_2 is not None
        close = bar.close.as_double()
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
                if ready:
                    self._remember_cross_state(close, base_line)
                return
            is_long = is_short = in_position = False
        if not ready:
            return
        if self._previous_close is None or self._previous_base_line is None:
            self._remember_cross_state(close, base_line)
            return
        if self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id):
            self._remember_cross_state(close, base_line)
            return

        direction = magic_channel_signal(
            close=close,
            previous_close=self._previous_close,
            base_line=base_line,
            previous_base_line=self._previous_base_line,
            displaced_lead_1=displaced_lead_1,
            displaced_lead_2=displaced_lead_2,
        )
        if direction == "LONG" and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
        elif direction == "SHORT" and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)
        elif is_long:
            self._refresh_protective_orders(close, is_long=True)
        elif is_short:
            self._refresh_protective_orders(close, is_long=False)
        else:
            self.cancel_all_orders(trade_id)
        self._remember_cross_state(close, base_line)

    def _open_or_defer(self, side: OrderSide, close: float, *, reverse: bool) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        if reverse:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter_with_protection(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter_with_protection(side, price)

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
        """Percent stop from the actual average fill; a missing record fails closed."""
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _update_channel(self, bar: Bar) -> tuple[float | None, float | None, float | None]:
        """Append one bar and return base plus displaced spans when available."""
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        if len(self._highs) < max(self.config.base_period, self.config.lagging_span_period):
            return None, None, None
        highs = list(self._highs)
        lows = list(self._lows)
        conversion = channel_midpoint(highs, lows, self.config.conversion_period)
        base_line = channel_midpoint(highs, lows, self.config.base_period)
        lead_1 = (conversion + base_line) / 2.0
        lead_2 = channel_midpoint(highs, lows, self.config.lagging_span_period)
        self._channel_points.append((lead_1, lead_2))
        if len(self._channel_points) <= self.config.displacement:
            return base_line, None, None
        displaced_lead_1, displaced_lead_2 = self._channel_points[0]
        return base_line, displaced_lead_1, displaced_lead_2

    def _protective_prices(self, close: float, *, is_long: bool) -> tuple[float, float]:
        return protective_prices(
            close=close,
            is_long=is_long,
            stop_loss_percent=self.config.stop_loss_percent,
            take_profit_percent=self.config.take_profit_percent,
        )

    def _enter_with_protection(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        stop_price, take_profit_price = self._protective_prices(close, is_long=side == OrderSide.BUY)
        contingent_orders(self).submit_bracket(
            instrument_id=self.instrument.id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit_price),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_price),
        )

    def _refresh_protective_orders(self, close: float, *, is_long: bool) -> None:
        """Replace active exits so the next bar uses levels from this close."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        # Protective exits always cover the actual position, never a configured size.
        quantity = positions[0].quantity
        self.cancel_all_orders(self.config.instrument_id)
        stop_price, take_profit_price = self._protective_prices(close, is_long=is_long)
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            self.instrument.id,
            exit_side,
            quantity,
            self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        take_profit_order = self.order_factory.limit(
            self.instrument.id,
            exit_side,
            quantity,
            self.instrument.make_price(take_profit_price),
            post_only=False,
            reduce_only=True,
        )
        self.submit_order(stop_order)
        self.submit_order(take_profit_order)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def _remember_cross_state(self, close: float, base_line: float) -> None:
        self._previous_close = close
        self._previous_base_line = base_line

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._channel_points.clear()
        self._previous_close = None
        self._previous_base_line = None
        self._exit_pending = False
        self._deferred_entry = None

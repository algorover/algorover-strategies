from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "g-channel-trend-detection"

@dataclass(frozen=True)
class ChannelUpdate:
    """Return the recursive channel values, trend state, and reversal signal."""

    upper: float
    lower: float
    bullish: bool | None
    signal: str | None
    bars_since_upper_cross: int | None
    bars_since_lower_cross: int | None


def update_channel(
    *,
    close: float,
    previous_close: float | None,
    previous_upper: float | None,
    previous_lower: float | None,
    previous_bullish: bool | None,
    bars_since_upper_cross: int | None,
    bars_since_lower_cross: int | None,
    length: int,
    show_cross: bool,
) -> ChannelUpdate:
    """Apply one Pine bar while preserving nz, crossunder, and barssince semantics."""
    old_upper = previous_upper if previous_upper is not None else 0.0
    old_lower = previous_lower if previous_lower is not None else 0.0
    upper = max(close, old_upper) - (old_upper - old_lower) / length
    lower = min(close, old_lower) + (old_upper - old_lower) / length

    upper_cross = False
    lower_cross = False
    if previous_close is not None and previous_upper is not None and previous_lower is not None:
        upper_cross = upper < close and previous_upper >= previous_close
        lower_cross = lower < close and previous_lower >= previous_close

    next_upper_count = _next_barssince(bars_since_upper_cross, upper_cross)
    next_lower_count = _next_barssince(bars_since_lower_cross, lower_cross)
    bullish = None
    if next_upper_count is not None and next_lower_count is not None:
        bullish = next_upper_count <= next_lower_count

    signal = None
    if show_cross and previous_bullish is not None and bullish is not None:
        if bullish and not previous_bullish:
            signal = "BUY"
        elif not bullish and previous_bullish:
            signal = "SELL"

    return ChannelUpdate(
        upper=upper,
        lower=lower,
        bullish=bullish,
        signal=signal,
        bars_since_upper_cross=next_upper_count,
        bars_since_lower_cross=next_lower_count,
    )


def _next_barssince(previous: int | None, condition: bool) -> int | None:
    """Return Pine-compatible bars since a condition, including the initial na state."""
    if condition:
        return 0
    if previous is None:
        return None
    return previous + 1


def exit_levels(close: float, take_profit_percent: float, stop_loss_percent: float) -> dict[str, float]:
    """Return close-relative long and short exits recalculated for the current bar."""
    return {
        "long_take_profit": close * (1.0 + take_profit_percent / 100.0),
        "long_stop_loss": close * (1.0 - stop_loss_percent / 100.0),
        "short_take_profit": close * (1.0 - take_profit_percent / 100.0),
        "short_stop_loss": close * (1.0 + stop_loss_percent / 100.0),
    }


class GChannelTrendDetectionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the close-based G-Channel trend reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    take_profit_percent: PositiveFloat = 5.0
    stop_loss_percent: PositiveFloat = 2.0
    show_cross: bool = True
    warmup_days: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00224
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class GChannelTrendDetection(Strategy):
    """Faithful bar-based migration of FMZ strategy 452822.

    Opening bracket entries go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (formerly a fixed 1 ETH quantity). An opposite
    signal cancels the bracket and closes reduce-only first; the new bracket is submitted
    in ``on_position_closed`` only when flat with no pending orders. The source's
    close-relative bracket is re-anchored every bar, so an added ``stop_loss_pct`` loss
    exit is measured from the actual average entry price (``avg_px_open``) on completed
    bars and therefore survives a restart; a hit (or a net position without a strategy
    position record) cancels open orders and latches reduce-only closing until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, guarded reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GChannelTrendDetectionConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.previous_close: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None
        self.bullish: bool | None = None
        self.bars_since_upper_cross: int | None = None
        self.bars_since_lower_cross: int | None = None
        self.pending_reversal: tuple[OrderSide, dict[str, float], float] | None = None
        self._exit_pending = False
        self.stop_order: Order | None = None
        self.take_profit_order: Order | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._apply_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._apply_bar(bar)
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
        close = bar.close.as_double()
        levels = exit_levels(
            close,
            self.config.take_profit_percent,
            self.config.stop_loss_percent,
        )
        self._refresh_exit_orders(levels)
        if signal is None:
            return

        side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        if in_position:
            # Pine reverses the existing net position when the opposite entry fires; the
            # new bracket opens only once actually flat with nothing pending.
            self.pending_reversal = (side, levels, close)
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if not self._has_orders():
            self._submit_bracket(side, levels, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.stop_order = None
        self.take_profit_order = None
        if self.pending_reversal is None:
            return
        side, levels, price = self.pending_reversal
        self.pending_reversal = None
        if self._exit_pending or not self._is_flat() or self._has_orders():
            return
        self._submit_bracket(side, levels, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _apply_bar(self, bar: Bar) -> str | None:
        close = bar.close.as_double()
        update = update_channel(
            close=close,
            previous_close=self.previous_close,
            previous_upper=self.upper,
            previous_lower=self.lower,
            previous_bullish=self.bullish,
            bars_since_upper_cross=self.bars_since_upper_cross,
            bars_since_lower_cross=self.bars_since_lower_cross,
            length=self.config.length,
            show_cross=self.config.show_cross,
        )
        self.previous_close = close
        self.upper = update.upper
        self.lower = update.lower
        self.bullish = update.bullish
        self.bars_since_upper_cross = update.bars_since_upper_cross
        self.bars_since_lower_cross = update.bars_since_lower_cross
        return update.signal

    def _refresh_exit_orders(self, levels: dict[str, float]) -> None:
        if self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return
        try:
            stop = self.instrument.make_price(
                levels["long_stop_loss"] if is_long else levels["short_stop_loss"]
            )
            take_profit = self.instrument.make_price(
                levels["long_take_profit"] if is_long else levels["short_take_profit"]
            )
        except ValueError:
            self.log.warning("Calculated exit price is outside instrument limits")
            return

        if self.stop_order is not None and self.stop_order.is_open:
            if self.stop_order.trigger_price != stop:
                self.modify_order(self.stop_order, trigger_price=stop)
        if self.take_profit_order is not None and self.take_profit_order.is_open:
            if self.take_profit_order.price != take_profit:
                self.modify_order(self.take_profit_order, price=take_profit)

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, side: OrderSide, levels: dict[str, float], price: float) -> None:
        assert self.instrument is not None
        is_long = side == OrderSide.BUY
        try:
            stop = self.instrument.make_price(
                levels["long_stop_loss"] if is_long else levels["short_stop_loss"]
            )
            take_profit = self.instrument.make_price(
                levels["long_take_profit"] if is_long else levels["short_take_profit"]
            )
        except ValueError:
            self.log.warning("Calculated bracket price is outside instrument limits")
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=stop,
            tp_price=take_profit,
            tp_post_only=False,
        )
        # Bracket ordering is entry, stop loss, then take profit.
        self.stop_order = order_list.orders[1]
        self.take_profit_order = order_list.orders[2]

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
        self.pending_reversal = None
        self.stop_order = None
        self.take_profit_order = None
        self._exit_pending = False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.previous_close = None
        self.upper = None
        self.lower = None
        self.bullish = None
        self.bars_since_upper_cross = None
        self.bars_since_lower_cross = None
        self.pending_reversal = None
        self.stop_order = None
        self.take_profit_order = None
        self._exit_pending = False

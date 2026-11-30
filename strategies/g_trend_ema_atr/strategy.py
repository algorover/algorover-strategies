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


STRATEGY_SLUG = "g-trend-ema-atr"

@dataclass(frozen=True)
class SignalUpdate:
    """Return the updated indicators and the order direction for one closed bar."""

    upper: float
    lower: float
    bullish: bool | None
    bars_since_cross_up: int | None
    bars_since_cross_down: int | None
    ema: float
    atr: float | None
    atr_seed: tuple[float, ...]
    direction: OrderSide | None


def update_signals(
    *,
    high: float,
    low: float,
    close: float,
    previous_close: float | None,
    previous_upper: float | None,
    previous_lower: float | None,
    bars_since_cross_up: int | None,
    bars_since_cross_down: int | None,
    previous_ema: float | None,
    previous_atr: float | None,
    atr_seed: tuple[float, ...],
    length: int,
    ema_length: int,
    atr_length: int,
) -> SignalUpdate:
    """Apply Pine v4 G-Channel, EMA, ATR, barssince, and entry conditions."""
    old_upper = previous_upper if previous_upper is not None else 0.0
    old_lower = previous_lower if previous_lower is not None else 0.0
    upper = max(close, old_upper) - (old_upper - old_lower) / length
    lower = min(close, old_lower) + (old_upper - old_lower) / length

    cross_up = False
    cross_down = False
    if previous_close is not None and previous_upper is not None and previous_lower is not None:
        cross_up = previous_lower < previous_close and lower > close
        cross_down = previous_upper < previous_close and upper > close
    next_cross_up = _next_barssince(bars_since_cross_up, cross_up)
    next_cross_down = _next_barssince(bars_since_cross_down, cross_down)
    bullish = None
    if next_cross_up is not None and next_cross_down is not None:
        bullish = next_cross_down <= next_cross_up

    alpha = 2.0 / (ema_length + 1.0)
    ema = close if previous_ema is None else alpha * close + (1.0 - alpha) * previous_ema

    true_range = high - low
    if previous_close is not None:
        true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
    next_atr = previous_atr
    next_seed = atr_seed
    if previous_atr is None:
        next_seed = (*atr_seed, true_range)
        if len(next_seed) == atr_length:
            next_atr = sum(next_seed) / atr_length
            next_seed = ()
    else:
        next_atr = (previous_atr * (atr_length - 1) + true_range) / atr_length

    direction = None
    if next_atr is not None:
        if bullish is True and close < ema:
            direction = OrderSide.BUY
        elif bullish is False and close > ema:
            direction = OrderSide.SELL
    return SignalUpdate(
        upper=upper,
        lower=lower,
        bullish=bullish,
        bars_since_cross_up=next_cross_up,
        bars_since_cross_down=next_cross_down,
        ema=ema,
        atr=next_atr,
        atr_seed=next_seed,
        direction=direction,
    )


def _next_barssince(previous: int | None, condition: bool) -> int | None:
    """Return Pine-compatible bars since a condition, including its initial na state."""
    if condition:
        return 0
    return None if previous is None else previous + 1


def exit_levels(
    close: float,
    atr: float,
    stop_loss_atr_multiplier: float,
    take_profit_atr_multiplier: float,
) -> dict[str, float]:
    """Return the four close-relative ATR exit prices used by Pine strategy.exit."""
    return {
        "long_stop_loss": close - stop_loss_atr_multiplier * atr,
        "long_take_profit": close + take_profit_atr_multiplier * atr,
        "short_stop_loss": close + stop_loss_atr_multiplier * atr,
        "short_take_profit": close - take_profit_atr_multiplier * atr,
    }


class GTrendEmaAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 454146 on externally aggregated bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    ema_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    stop_loss_atr_multiplier: PositiveFloat = 2.0
    take_profit_atr_multiplier: PositiveFloat = 4.0
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class GTrendEmaAtr(Strategy):
    """Bar-based migration of the G-Channel, EMA, and ATR Pine strategy.

    Opening bracket entries go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (formerly a fixed 1 HYPE quantity). An opposite
    signal cancels the bracket and closes reduce-only first; the new bracket is submitted
    in ``on_position_closed`` only when flat with no pending orders. The source's ATR
    bracket is re-anchored to the close on repeated same-side signals, so an added
    ``stop_loss_pct`` loss exit is measured from the actual average entry price
    (``avg_px_open``) on completed bars and therefore survives a restart; a hit (or a net
    position without a strategy position record) cancels open orders and latches
    reduce-only closing until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, guarded reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GTrendEmaAtrConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_atr_multiplier < 0.1:
            raise ValueError("stop_loss_atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.previous_close: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None
        self.bars_since_cross_up: int | None = None
        self.bars_since_cross_down: int | None = None
        self.ema: float | None = None
        self.atr: float | None = None
        self.atr_seed: tuple[float, ...] = ()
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
        update = self._apply_bar(bar)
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
        if update.direction is None or update.atr is None:
            return
        close = bar.close.as_double()
        levels = exit_levels(
            close=close,
            atr=update.atr,
            stop_loss_atr_multiplier=self.config.stop_loss_atr_multiplier,
            take_profit_atr_multiplier=self.config.take_profit_atr_multiplier,
        )
        side = update.direction
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            self._refresh_exit_orders(levels, is_long=is_long)
            return
        if in_position:
            # Pine strategy.entry reverses the current net position on an opposite
            # condition; the new bracket opens only once actually flat with nothing pending.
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

    def _apply_bar(self, bar: Bar) -> SignalUpdate:
        update = update_signals(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            previous_close=self.previous_close,
            previous_upper=self.upper,
            previous_lower=self.lower,
            bars_since_cross_up=self.bars_since_cross_up,
            bars_since_cross_down=self.bars_since_cross_down,
            previous_ema=self.ema,
            previous_atr=self.atr,
            atr_seed=self.atr_seed,
            length=self.config.length,
            ema_length=self.config.ema_length,
            atr_length=self.config.atr_length,
        )
        self.previous_close = bar.close.as_double()
        self.upper = update.upper
        self.lower = update.lower
        self.bars_since_cross_up = update.bars_since_cross_up
        self.bars_since_cross_down = update.bars_since_cross_down
        self.ema = update.ema
        self.atr = update.atr
        self.atr_seed = update.atr_seed
        return update

    def _refresh_exit_orders(self, levels: dict[str, float], *, is_long: bool) -> None:
        assert self.instrument is not None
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
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        # The verified bracket return order is entry, stop loss, then take profit.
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
        self.bars_since_cross_up = None
        self.bars_since_cross_down = None
        self.ema = None
        self.atr = None
        self.atr_seed = ()
        self.pending_reversal = None
        self.stop_order = None
        self.take_profit_order = None
        self._exit_pending = False

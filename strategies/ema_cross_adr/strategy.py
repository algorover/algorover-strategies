from __future__ import annotations

from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-adr"


def crossed_over(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def crossed_under(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""
    return previous_fast >= previous_slow and fast < slow


def entry_direction(
    *,
    previous_short_ema: float,
    previous_long_ema: float,
    short_ema: float,
    long_ema: float,
    adr: float,
    minimum_adr: float,
) -> OrderSide | None:
    """Return the FMZ crossover side after applying its strict ADR threshold."""
    if adr <= minimum_adr:
        return None
    if crossed_over(previous_short_ema, previous_long_ema, short_ema, long_ema):
        return OrderSide.BUY
    if crossed_under(previous_short_ema, previous_long_ema, short_ema, long_ema):
        return OrderSide.SELL
    return None


def exit_levels(
    *,
    side: OrderSide,
    close: float,
    average_low: float,
    average_high: float,
    risk_reward_ratio: float,
) -> tuple[float, float]:
    """Return ``(stop_loss, take_profit)`` from the completed signal bar."""
    if side == OrderSide.BUY:
        stop_loss = average_low
        take_profit = close + (close - average_low) * risk_reward_ratio
        return stop_loss, take_profit
    stop_loss = average_high
    take_profit = close - (average_high - close) * risk_reward_ratio
    return stop_loss, take_profit


def closes_at_1600(ts_event: int) -> bool:
    """Match the source's hard-coded 15:59 UTC close condition."""
    bar_time = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=UTC)
    return bar_time.hour == 15 and bar_time.minute == 59


class EmaCrossAdrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the two-hour EMA crossover and ADR strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 10
    long_ema_length: PositiveInt = 50
    adr_length: PositiveInt = 14
    risk_reward_ratio: PositiveFloat = 2.0
    lookback_candles: PositiveInt = 10
    start_time: PositiveInt = 900
    end_time: PositiveInt = 1600
    minimum_adr: PositiveFloat = 10.0
    break_even_profit: PositiveFloat = 1.0
    break_even_risk_reward: PositiveFloat = 1.0
    daily_loss_limit: float = -2000.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class EmaCrossAdr(Strategy):
    """Bar-based port of FMZ strategy 446441.

    The source time-filter function always returns true. Its start/end inputs,
    daily-loss accumulator, and break-even calculations therefore do not alter
    entries or submitted exits. They remain in the config to preserve the FMZ
    parameter contract. Each crossover submits a market-entry bracket whose
    stop and target are frozen from the completed signal bar, matching the only
    source call to ``strategy.exit``. Opposite crossovers reverse the position.

    Opening brackets go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the fixed order_quantity), sized at the
    signal close of the market entry; the stop and target children are reduce-only.
    An opposite crossover cancels the old bracket and closes reduce-only first; the new
    bracket is deferred until ``on_position_closed`` proves the account flat with no
    pending orders. A position without a live protective stop order (e.g. after a
    restart, where the signal-bar stop cannot be rebuilt from a preset distance) is
    closed through a persistent exit latch that cancels open orders and keeps closing
    reduce-only until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    unprotected-position exit latch.
    """

    def __init__(self, config: EmaCrossAdrConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.short_ema = ExponentialMovingAverage(config.short_ema_length)
        self.long_ema = ExponentialMovingAverage(config.long_ema_length)
        self.adr = AverageTrueRange(
            config.adr_length,
            ma_type=MovingAverageType.SIMPLE,
        )
        self.average_low = SimpleMovingAverage(config.lookback_candles)
        self.average_high = SimpleMovingAverage(config.lookback_candles)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous = self._indicator_state()
        self._update_indicators(bar)
        current = self._indicator_state()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._has_protective_stop()
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if previous is None or current is None:
            return

        if closes_at_1600(bar.ts_event):
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
            return

        side = entry_direction(
            previous_short_ema=previous[0],
            previous_long_ema=previous[1],
            short_ema=current[0],
            long_ema=current[1],
            adr=current[2],
            minimum_adr=float(self.config.minimum_adr),
        )
        if side is None:
            return

        same_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if same_side:
            return
        if not in_position and self._has_pending_orders():
            return

        close = bar.close.as_double()
        stop_loss, take_profit = exit_levels(
            side=side,
            close=close,
            average_low=current[3],
            average_high=current[4],
            risk_reward_ratio=float(self.config.risk_reward_ratio),
        )
        if in_position:
            # Pine reversals cancel the old bracket and flatten; the new bracket opens
            # only once the account is actually flat with nothing pending.
            self._deferred_entry = (side, close, stop_loss, take_profit)
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._submit_entry(side, close, stop_loss, take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop_loss, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price, stop_loss, take_profit)

    def _has_protective_stop(self) -> bool:
        """Return whether a live stop order still protects the strategy position."""
        orders = self.cache.orders(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return any(
            order.order_type == OrderType.STOP_MARKET and not order.is_closed for order in orders
        )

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.short_ema.update_raw(close)
        self.long_ema.update_raw(close)
        self.adr.update_raw(high, low, close)
        self.average_low.update_raw(low)
        self.average_high.update_raw(high)

    def _indicator_state(self) -> tuple[float, float, float, float, float] | None:
        """Return ready indicator values in signal-evaluation order."""
        if not (
            self.short_ema.initialized
            and self.long_ema.initialized
            and self.adr.initialized
            and self.average_low.initialized
            and self.average_high.initialized
        ):
            return None
        return (
            float(self.short_ema.value),
            float(self.long_ema.value),
            float(self.adr.value),
            float(self.average_low.value),
            float(self.average_high.value),
        )

    def _has_pending_orders(self) -> bool:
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

    def _submit_entry(
        self,
        side: OrderSide,
        price: float,
        stop_loss: float,
        take_profit: float,
    ) -> bool:
        assert self.instrument is not None
        try:
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Entry bracket rejected by instrument precision: {exc}")
            return False
        quantity = self._qty(price)
        if quantity is None:
            return False
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=target_price,
            tp_post_only=False,
            sl_trigger_price=stop_price,
        )
        return True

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
        self.short_ema.reset()
        self.long_ema.reset()
        self.adr.reset()
        self.average_low.reset()
        self.average_high.reset()
        self._exit_pending = False
        self._deferred_entry = None

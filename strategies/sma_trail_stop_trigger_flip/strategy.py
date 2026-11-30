from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-trail-stop-trigger-flip"


class SmaTrailStopTriggerFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 15
    slow_length: PositiveInt = 45
    use_stop_loss: bool = True
    trail_loss_pct: PositiveFloat = 0.03
    use_stop_trigger: bool = True
    stop_trigger_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaTrailStopTriggerFlip(Strategy):
    """SMA crossover flip with percent trailing stop and optional profit trigger gate.

    FMZ index 4739 (Best-Trailing-Stop-Strategy.md). Long on SMA15/45 cross up,
    short on cross down; exits only on trailing stop (``low`` ratchet ``trail_loss_pct``
    below bar low for longs). Optional ``stop_trigger_pct`` profit gate must be hit
    before the trail is active. Source ``period: 2d`` → ``1-DAY-LAST-EXTERNAL``
    (Binance has no 2-day kline).

    Review 2026-08-20: set ``entry_price`` on SMA cross before trigger/trail math;
    stop hits use Pine ``crossunder(low, stop[1])`` / ``crossover(high, stop[1])``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders; the trail
    state is still reset on the signal bar as in the source. The source trailing stop arms only after the profit trigger, so it is not a loss exit from entry.
    The added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches
    the percentage from the actual average entry, then latches until flat with nothing
    pending.
    """

    def __init__(self, config: SmaTrailStopTriggerFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.trail_loss_pct <= 0.99:
            raise ValueError("trail_loss_pct must be between 0.0001 and 0.99")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._buy_trend = False
        self._sell_trend = False
        self._entry_price = 0.0
        self._long_trail_stop = 0.0
        self._short_trail_stop = 0.0
        self._prev_long_trail_stop = 0.0
        self._prev_short_trail_stop = 0.0
        self._long_trigger_hit = False
        self._short_trigger_hit = False
        self._prev_high: float | None = None
        self._prev_low: float | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._clear_trail()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        closing = bool((signals["close_long"] and is_long) or (signals["close_short"] and is_short))
        if closing:
            self._clear_trail()
            is_long = is_short = False
        side = None
        if not self._has_pending():
            if signals["enter_long"] and not is_long:
                side = OrderSide.BUY
            elif signals["enter_short"] and not is_short:
                side = OrderSide.SELL
        if side is not None:
            if in_position and not closing:
                self._clear_trail()
            self._mark_entry(side, close)
        if closing or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        enter_long = self._prev_fast <= self._prev_slow and fast > slow
        enter_short = self._prev_fast >= self._prev_slow and fast < slow
        prev_buy = self._buy_trend
        prev_sell = self._sell_trend
        if enter_long:
            self._buy_trend = True
            self._sell_trend = False
            self._entry_price = close
            self._long_trigger_hit = False
            self._short_trigger_hit = False
        elif enter_short:
            self._sell_trend = True
            self._buy_trend = False
            self._entry_price = close
            self._long_trigger_hit = False
            self._short_trigger_hit = False
        change_trend = (self._buy_trend and prev_sell) or (self._sell_trend and prev_buy)
        if change_trend:
            self._long_trigger_hit = False
            self._short_trigger_hit = False

        close_long = close_short = False
        if trade and self.config.use_stop_loss:
            trail_pct = float(self.config.trail_loss_pct)
            trigger_pct = float(self.config.stop_trigger_pct)
            use_trigger = self.config.use_stop_trigger

            if self._buy_trend:
                if use_trigger and self._entry_price > 0.0 and high >= self._entry_price * (1.0 + trigger_pct):
                    self._long_trigger_hit = True
                self._prev_long_trail_stop = self._long_trail_stop
                stop_value = low * (1.0 - trail_pct)
                self._long_trail_stop = max(stop_value, self._long_trail_stop)
                trail_active = not use_trigger or self._long_trigger_hit
                if (
                    trail_active
                    and self._prev_long_trail_stop > 0.0
                    and prev_low is not None
                    and prev_low >= self._prev_long_trail_stop
                    and low < self._prev_long_trail_stop
                ):
                    close_long = True
            else:
                self._long_trail_stop = 0.0
                self._prev_long_trail_stop = 0.0

            if self._sell_trend:
                if use_trigger and self._entry_price > 0.0 and low <= self._entry_price * (1.0 - trigger_pct):
                    self._short_trigger_hit = True
                self._prev_short_trail_stop = self._short_trail_stop
                stop_value = high * (1.0 + trail_pct)
                if self._short_trail_stop <= 0.0:
                    self._short_trail_stop = stop_value
                else:
                    self._short_trail_stop = min(stop_value, self._short_trail_stop)
                trail_active = not use_trigger or self._short_trigger_hit
                if (
                    trail_active
                    and self._prev_short_trail_stop > 0.0
                    and prev_high is not None
                    and prev_high <= self._prev_short_trail_stop
                    and high > self._prev_short_trail_stop
                ):
                    close_short = True
            else:
                self._short_trail_stop = 0.0
                self._prev_short_trail_stop = 0.0

        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_high = high
        self._prev_low = low
        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "close_long": close_long,
            "close_short": close_short,
        }

    def _mark_entry(self, side: OrderSide, close: float) -> None:
        """Source entry-bar state reset (applied on the signal bar, as in the source)."""
        self._entry_price = close
        if side == OrderSide.BUY:
            self._long_trail_stop = 0.0
            self._prev_long_trail_stop = 0.0
            self._long_trigger_hit = False
        else:
            self._short_trail_stop = 0.0
            self._prev_short_trail_stop = 0.0
            self._short_trigger_hit = False

    def _clear_trail(self) -> None:
        self._entry_price = 0.0
        self._long_trail_stop = 0.0
        self._short_trail_stop = 0.0
        self._prev_long_trail_stop = 0.0
        self._prev_short_trail_stop = 0.0
        self._long_trigger_hit = False
        self._short_trigger_hit = False

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._buy_trend = False
        self._sell_trend = False
        self._prev_high = None
        self._prev_low = None
        self._clear_trail()
        self._exit_pending = False
        self._deferred_entry = None

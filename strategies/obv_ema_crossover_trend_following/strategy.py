from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TriggerType
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "obv-ema-crossover-trend-following"


class _PineRma:
    """Pine-compatible running moving average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineEma:
    """Pine-compatible EMA seeded by its first non-null input."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class AdjustedObvEmaSignal:
    """Compute crossover signals for volume squared over ATR cumulative flow."""

    def __init__(
        self,
        atr_period: int,
        atr_multiplier: float,
        fast_ema_period: int,
        slow_ema_period: int,
    ) -> None:
        if atr_period < 1 or fast_ema_period < 1 or slow_ema_period < 1:
            raise ValueError("indicator periods must be positive")
        if atr_multiplier <= 0.0:
            raise ValueError("atr_multiplier must be positive")
        if fast_ema_period >= slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        self._atr = _PineRma(atr_period)
        self._fast = _PineEma(fast_ema_period)
        self._slow = _PineEma(slow_ema_period)
        self._previous_close: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self.obv = 0.0

    def update(self, high: float, low: float, close: float, volume: float) -> tuple[bool, bool]:
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self._atr.update(true_range)
        self._previous_close = close
        if atr is None or previous_close is None:
            return False, False

        if close > previous_close:
            self.obv += volume * (volume / atr)
        elif close < previous_close:
            self.obv -= volume * (volume / atr)

        fast = self._fast.update(self.obv)
        slow = self._slow.update(self.obv)
        crosses_up = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and self._previous_fast <= self._previous_slow
            and fast > slow
        )
        crosses_down = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and self._previous_fast >= self._previous_slow
            and fast < slow
        )
        self._previous_fast = fast
        self._previous_slow = slow
        return crosses_up, crosses_down

    def reset(self) -> None:
        self._atr.reset()
        self._fast.reset()
        self._slow.reset()
        self._previous_close = None
        self._previous_fast = None
        self._previous_slow = None
        self.obv = 0.0


class ObvEmaCrossoverTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 3
    atr_multiplier: PositiveFloat = 1.0
    slow_ema_period: PositiveInt = 24
    fast_ema_period: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 5000.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ObvEmaCrossoverTrendFollowing(Strategy):
    """Trade adjusted-OBV EMA crossovers with source-equivalent reversals and stops.

    FMZ strategy 442252 uses one-hour bars. Its OBV increment is signed volume
    multiplied by volume divided by ATR. A fast 6-period EMA crossing a slow
    24-period EMA reverses the position. The protective stop is three percent
    from the entry fill. The source calculates a take-profit level but never
    attaches it to an exit, so take_profit_pct is retained as an inert source
    parameter and no take-profit order is submitted. The source also declares
    atr_multiplier without using it, so that parameter is retained but inert.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_quantity``). A reversal cancels the
    stop and closes reduce-only first, opening only in ``on_position_closed`` once flat
    with no pending orders. The reduce-only venue stop is rebuilt from the actual
    average fill (``avg_px_open``) when an open position has none (restart or lost
    order); a missing strategy position record or an already breached rebuilt level
    cancels open orders and closes reduce-only, latching until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop rebuild from avg_px_open and exit latch.
    """

    def __init__(self, config: ObvEmaCrossoverTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._signal = AdjustedObvEmaSignal(
            int(config.atr_period),
            float(config.atr_multiplier),
            int(config.fast_ema_period),
            int(config.slow_ema_period),
        )
        self._entry_order_id: ClientOrderId | None = None
        self._stop_order_id: ClientOrderId | None = None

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
        crosses_up, crosses_down = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._has_inflight_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        close = bar.close.as_double()
        risk_exit = (
            in_position and not self._exit_pending
            and not self._ensure_stop(is_long=is_long, close=close)
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        side = None
        if crosses_up and not is_long:
            side = OrderSide.BUY
        elif crosses_down and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Cancel the stop and close first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, close)

    def _ensure_stop(self, *, is_long: bool, close: float) -> bool:
        """Keep a reduce-only venue stop on the open position.

        After a restart or a lost stop order the stop is rebuilt at ``stop_loss_pct``
        from the actual average fill (``avg_px_open``). Returns False when the position
        must be closed instead: no strategy position record, or the rebuilt level is
        already breached by the completed bar close.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        if self._has_open_stop():
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        pct = float(self.config.stop_loss_pct)
        if is_long:
            if close * 100.0 <= entry * (100.0 - pct):
                return False
            self._submit_stop(OrderSide.SELL, positions[0].quantity, entry * (1.0 - pct / 100.0))
        else:
            if close * 100.0 >= entry * (100.0 + pct):
                return False
            self._submit_stop(OrderSide.BUY, positions[0].quantity, entry * (1.0 + pct / 100.0))
        return True

    def _has_open_stop(self) -> bool:
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return any(order.is_reduce_only for order in orders)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        result = self._signal.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        return result if trade else (False, False)

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        if self._entry_order_id is None or event.client_order_id != self._entry_order_id:
            if self._stop_order_id is not None and event.client_order_id == self._stop_order_id:
                self._stop_order_id = None
            return

        self._entry_order_id = None
        entry_price = event.last_px.as_double()
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        if event.order_side == OrderSide.BUY:
            stop_side = OrderSide.SELL
            stop_price = entry_price * (1.0 - stop_fraction)
        else:
            stop_side = OrderSide.BUY
            stop_price = entry_price * (1.0 + stop_fraction)
        self._submit_stop(stop_side, event.last_qty, stop_price)

    def _submit_stop(self, side: OrderSide, quantity, stop_price: float) -> None:
        assert self.instrument is not None
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_price),
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=True,
        )
        self._stop_order_id = stop.client_order_id
        self.submit_order(stop)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._entry_order_id = None
        self._stop_order_id = None
        self._exit_pending = False
        self._deferred_entry = None

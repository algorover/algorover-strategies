from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _SupertrendState:
    """Pine v3 Supertrend recurrence used by both source timeframes."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[int, int]:
        previous_trend = self.trend
        raw_up = (high + low) / 2.0 - self.factor * atr
        raw_down = (high + low) / 2.0 + self.factor * atr

        if self.trend_up is None or self.trend_down is None:
            previous_up = raw_up
            previous_down = raw_down
        else:
            previous_up = self.trend_up
            previous_down = self.trend_down

        prior_close = close if self.previous_close is None else self.previous_close
        self.trend_up = max(raw_up, previous_up) if prior_close > previous_up else raw_up
        self.trend_down = min(raw_down, previous_down) if prior_close < previous_down else raw_down

        if close > previous_down:
            self.trend = 1
        elif close < previous_up:
            self.trend = -1
        else:
            self.trend = previous_trend
        self.previous_close = close
        return previous_trend, self.trend

    def reset(self) -> None:
        self.trend_up = None
        self.trend_down = None
        self.trend = 1
        self.previous_close = None


STRATEGY_SLUG = "dual-timeframe-supertrend-tracking"


class DualTimeframeSupertrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    factor: PositiveFloat = 1.0
    atr_period: PositiveInt = 1
    take_profit_ticks: PositiveInt = 500
    stop_loss_ticks: PositiveInt = 400
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualTimeframeSupertrendTracking(Strategy):
    """Track aligned Supertrend reversals on the source and main timeframes.

    FMZ 427591 executes on two-hour bars and requests a 120-minute main
    Supertrend, so the representable source defaults make both streams the same
    completed bar. Long and short entries occur only on a source-trend reversal
    aligned with the main trend. Profit and loss distances retain Pine's tick
    units and are evaluated against each completed bar's range.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. A tick profit/loss exit (measured from the actual average entry
    price) latches: open orders are cancelled and the position keeps closing reduce-only
    until flat with nothing pending; no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(self, config: DualTimeframeSupertrendTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._source_supertrend = _SupertrendState(float(config.factor))
        self._main_supertrend = _SupertrendState(float(config.factor))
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
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signal is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if (is_long or is_short) and self._protective_exit_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return

        if signal == 1 and not is_long:
            side = OrderSide.BUY
        elif signal == -1 and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if is_long or is_short:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> int | None:
        self._atr.handle_bar(bar)
        if not self._atr.initialized:
            return None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr = float(self._atr.value)
        previous_source, source = self._source_supertrend.update(high, low, close, atr)
        _, main = self._main_supertrend.update(high, low, close, atr)
        if source == 1 and previous_source == -1 and main == 1:
            return 1
        if source == -1 and previous_source == 1 and main == -1:
            return -1
        return 0

    def _protective_exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        position = positions[0] if positions else None
        if position is None or not position.is_open or self.instrument is None:
            return False
        entry = float(position.avg_px_open)
        tick = self.instrument.price_increment.as_double()
        profit = float(self.config.take_profit_ticks) * tick
        loss = float(self.config.stop_loss_ticks) * tick
        if is_long:
            return bar.high.as_double() >= entry + profit or bar.low.as_double() <= entry - loss
        return bar.low.as_double() <= entry - profit or bar.high.as_double() >= entry + loss

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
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
        self._atr.reset()
        self._source_supertrend.reset()
        self._main_supertrend.reset()
        self._exit_pending = False
        self._deferred_entry = None

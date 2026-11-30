from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def source_signal_direction(
    *,
    previous_close: float,
    previous_ema: float,
    close: float,
    ema: float,
    placeholder_scale: float,
) -> int:
    """Return 1 for long, -1 for short, or 0 for no source signal."""
    nupl = close * placeholder_scale
    relative_unrealized_profit = close * placeholder_scale
    crossed_above = close > ema and previous_close <= previous_ema
    crossed_below = close < ema and previous_close >= previous_ema
    if crossed_above and nupl > 0.0 and relative_unrealized_profit > 0.0:
        return 1
    if crossed_below and nupl < 0.0 and relative_unrealized_profit < 0.0:
        return -1
    return 0


def stop_price(*, close: float, direction: int, stop_loss_fraction: float) -> float:
    """Return the source stop recalculated from the latest closed bar."""
    if direction > 0:
        return close * (1.0 - stop_loss_fraction)
    return close * (1.0 + stop_loss_fraction)


def stop_touched(*, low: float, high: float, direction: int, active_stop: float) -> bool:
    """Return whether a bar touched the stop active before that bar closed."""
    if direction > 0:
        return low <= active_stop
    return high >= active_stop


STRATEGY_SLUG = "ema100-nupl-relative-unrealized-profit"


class Ema100NuplRelativeUnrealizedProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 454336 daily EMA and placeholder-profit strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 100
    placeholder_scale: PositiveFloat = 0.0001
    stop_loss_fraction: PositiveFloat = 0.10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 180
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class Ema100NuplRelativeUnrealizedProfit(Strategy):
    """Trade FMZ 454336 signals and its close-relative stop on daily bars.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the source fixed quantity maps to
    ``order_fraction``). The source stop, recalculated from each closed bar, is kept;
    the added ``stop_loss_pct`` loss exit bounds the loss from the actual average
    entry. Either stop cancels open orders and closes reduce-only through a latch
    until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: Ema100NuplRelativeUnrealizedProfitConfig) -> None:
        super().__init__(config)
        if not 0.001 <= config.stop_loss_fraction < 1.0:
            raise ValueError("stop_loss_fraction must be at least 0.001 and below 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self._previous_close: float | None = None
        self._previous_ema: float | None = None
        self._direction = 0
        self._active_stop: float | None = None
        self._exit_pending = False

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
            self._update_indicator_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_ema = self._previous_ema
        self.ema.update_raw(close)
        current_ema = self.ema.value
        self._trade(bar, close, previous_close, previous_ema, current_ema)
        self._previous_close = close
        self._previous_ema = current_ema

    def _trade(self, bar: Bar, close: float, previous_close, previous_ema, current_ema) -> None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        source_stop = (
            in_position
            and self._direction != 0
            and self._active_stop is not None
            and stop_touched(
                low=low,
                high=high,
                direction=self._direction,
                active_stop=self._active_stop,
            )
        )
        stop_hit = in_position and (source_stop or self._stop_hit(high, low, is_long=is_long))
        if self._exit_pending or stop_hit:
            self._clear_position_state()
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return
        if not in_position and self._direction != 0:
            # Entry never filled or the position closed elsewhere: reset source state.
            self._clear_position_state()

        if (
            self._direction == 0
            and not in_position
            and previous_close is not None
            and previous_ema is not None
            and self.ema.initialized
        ):
            direction = source_signal_direction(
                previous_close=previous_close,
                previous_ema=previous_ema,
                close=close,
                ema=current_ema,
                placeholder_scale=self.config.placeholder_scale,
            )
            if direction != 0 and self._submit_entry(direction, close):
                self._direction = direction
                self._active_stop = stop_price(
                    close=close,
                    direction=direction,
                    stop_loss_fraction=self.config.stop_loss_fraction,
                )
        elif self._direction != 0:
            self._active_stop = stop_price(
                close=close,
                direction=self._direction,
                stop_loss_fraction=self.config.stop_loss_fraction,
            )

    def _update_indicator_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.ema.update_raw(close)
        self._previous_close = close
        self._previous_ema = self.ema.value

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
        self._exit_pending = True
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
            # Net position without a strategy position record: exit rather than hold.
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

    def _submit_entry(self, direction: int, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
                quantity=quantity,
            ),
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

    def _clear_position_state(self) -> None:
        self._direction = 0
        self._active_stop = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self._previous_close = None
        self._previous_ema = None
        self._clear_position_state()
        self._exit_pending = False

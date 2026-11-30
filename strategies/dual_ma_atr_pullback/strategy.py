from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-atr-pullback"


def pullback_states(
    *,
    high: float,
    low: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
) -> tuple[bool, bool]:
    """Return the current long-pullback and short-rally states."""
    trend_up = fast_ema > slow_ema
    trend_down = fast_ema < slow_ema
    return (
        trend_up and close < fast_ema and low > slow_ema,
        trend_down and close > fast_ema and high < slow_ema,
    )


def entry_direction(
    *,
    open_price: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
    previous_pullback: bool,
    previous_rally: bool,
) -> str | None:
    """Evaluate the source strategy's current-bar recovery conditions."""
    if (
        fast_ema > slow_ema
        and previous_pullback
        and open_price < fast_ema
        and close > fast_ema
    ):
        return "LONG"
    if (
        fast_ema < slow_ema
        and previous_rally
        and open_price > fast_ema
        and close < fast_ema
    ):
        return "SHORT"
    return None


def true_range(*, high: float, low: float, previous_close: float | None) -> float:
    """Calculate the true range used by Pine Script's ATR."""
    if previous_close is None:
        return high - low
    return max(high - low, abs(high - previous_close), abs(low - previous_close))


def protective_prices(
    *,
    entry_price: float,
    atr: float,
    stop_loss_multiplier: float,
    is_long: bool,
) -> tuple[float, float]:
    """Return stop and target prices with the source strategy's 1:2 ratio."""
    risk = atr * stop_loss_multiplier
    if is_long:
        return entry_price - risk, entry_price + 2.0 * risk
    return entry_price + risk, entry_price - 2.0 * risk


class DualMaAtrPullbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual-EMA pullback strategy.

    The legacy ``notional_fraction`` of live account balance is replaced by managed
    sizing: ``initial_capital * leverage * order_fraction`` is the opening notional,
    capped by Runtime current equity, gross position and reserved opening orders.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 10
    slow_ema_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    stop_loss_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMaAtrPullback(Strategy):
    """Trade trend pullback recoveries with fixed ATR brackets.

    Signals and ATR values are calculated from completed two-hour bars. Protective
    levels remain fixed at the values calculated on the signal bar, matching the
    source strategy's exit order construction.
    """

    def __init__(self, config: DualMaAtrPullbackConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._atr_value = 0.0
        self._atr_count = 0
        self._atr_seed_sum = 0.0
        self._previous_close: float | None = None
        self._previous_pullback = False
        self._previous_rally = False
        self._stop_price = 0.0
        self._target_price = 0.0
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        required = self.config.bar_type.spec.timedelta * max(
            self.config.slow_ema_period,
            self.config.atr_period,
        )
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}, but {required} is required")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_bar_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_pullback = self._previous_pullback
        previous_rally = self._previous_rally
        self._update_bar_state(bar)
        if self._exit_pending:
            self._latch_risk_exit()
            return
        if not self._indicators_ready():
            return
        if self._has_pending_orders():
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            self._manage_position(bar, is_long=True)
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self._manage_position(bar, is_long=False)
            return

        direction = entry_direction(
            open_price=bar.open.as_double(),
            close=bar.close.as_double(),
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            previous_pullback=previous_pullback,
            previous_rally=previous_rally,
        )

        if direction == "LONG":
            self._enter(OrderSide.BUY, bar.close.as_double(), is_long=True)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, bar.close.as_double(), is_long=False)

    def _update_bar_state(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        current_range = true_range(high=high, low=low, previous_close=self._previous_close)
        self._previous_close = close
        self._update_atr(current_range)
        if self.fast_ema.initialized and self.slow_ema.initialized:
            self._previous_pullback, self._previous_rally = pullback_states(
                high=high,
                low=low,
                close=close,
                fast_ema=self.fast_ema.value,
                slow_ema=self.slow_ema.value,
            )

    def _update_atr(self, current_range: float) -> None:
        period = self.config.atr_period
        if self._atr_count < period:
            self._atr_seed_sum += current_range
            self._atr_count += 1
            if self._atr_count == period:
                self._atr_value = self._atr_seed_sum / period
            return
        self._atr_value = ((self._atr_value * (period - 1)) + current_range) / period

    def _indicators_ready(self) -> bool:
        return (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self._atr_count >= self.config.atr_period
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _manage_position(self, bar: Bar, *, is_long: bool) -> None:
        if self._stop_price <= 0.0 or self._target_price <= 0.0:
            # No signal-bar bracket (e.g. restart with an open position): rebuild it
            # from the actual average fill and the current ATR.
            average = self._average_entry()
            if average is None or self._atr_value <= 0.0:
                self._latch_risk_exit()
                return
            self._stop_price, self._target_price = protective_prices(
                entry_price=average,
                atr=self._atr_value,
                stop_loss_multiplier=self.config.stop_loss_multiplier,
                is_long=is_long,
            )
        if is_long:
            exit_reached = (
                bar.low.as_double() <= self._stop_price
                or bar.high.as_double() >= self._target_price
            )
        else:
            exit_reached = (
                bar.high.as_double() >= self._stop_price
                or bar.low.as_double() <= self._target_price
            )
        if exit_reached:
            self._latch_risk_exit()

    def _latch_risk_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if self._has_position():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False
            self._stop_price = 0.0
            self._target_price = 0.0

    def _has_position(self) -> bool:
        return bool(
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, *, is_long: bool) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        self._stop_price, self._target_price = protective_prices(
            entry_price=price,
            atr=self._atr_value,
            stop_loss_multiplier=self.config.stop_loss_multiplier,
            is_long=is_long,
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Size one opening from config budget, capped by the Runtime exposure snapshot."""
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._atr_value = 0.0
        self._atr_count = 0
        self._atr_seed_sum = 0.0
        self._previous_close = None
        self._previous_pullback = False
        self._previous_rally = False
        self._stop_price = 0.0
        self._target_price = 0.0
        self._exit_pending = False

from __future__ import annotations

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def crossover_signal(
    *,
    previous_close: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
) -> str | None:
    """Return the FMZ entry direction using the current completed-bar EMAs."""
    if min(previous_close, close, fast_ema, slow_ema) <= 0.0:
        return None
    if fast_ema > slow_ema and previous_close < fast_ema and close > fast_ema:
        return "LONG"
    if fast_ema < slow_ema and previous_close > fast_ema and close < fast_ema:
        return "SHORT"
    return None


def fixed_exit_prices(
    *,
    entry_price: float,
    is_long: bool,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Calculate the fixed stop and take-profit prices from the entry price."""
    stop_ratio = stop_loss_pct / 100.0
    target_ratio = take_profit_pct / 100.0
    if is_long:
        return entry_price * (1.0 - stop_ratio), entry_price * (1.0 + target_ratio)
    return entry_price * (1.0 + stop_ratio), entry_price * (1.0 - target_ratio)


def next_trailing_stop(
    *,
    close: float,
    atr: float,
    atr_multiplier: float,
    entry_price: float,
    is_long: bool,
    previous_stop: float | None,
) -> float:
    """Advance the close-based ATR stop without allowing it past breakeven."""
    distance = atr * atr_multiplier
    if is_long:
        candidate = max(close - distance, entry_price)
        return max(candidate, previous_stop) if previous_stop is not None else candidate
    candidate = min(close + distance, entry_price)
    return min(candidate, previous_stop) if previous_stop is not None else candidate


STRATEGY_SLUG = "dual-ema-pullback-atr"


class DualEmaPullbackAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 38
    slow_ema_period: PositiveInt = 62
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 11
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaPullbackAtr(Strategy):
    """Trade dual-EMA pullback crossovers with fixed and ATR trailing exits.

    The source plotting toggle does not gate its trailing exit calculation, so
    this migration keeps the ATR stop active together with the fixed exits.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. An
    opposite signal only closes reduce-only; a new entry needs a flat account
    with no working orders. A fixed or trailing stop hit latches reduce-only
    closes until the strategy is actually flat with no working orders.
    """

    def __init__(self, config: DualEmaPullbackAtrConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._previous_close: float | None = None
        self._previous_atr_close: float | None = None
        self._atr_value = 0.0
        self._atr_count = 0
        self._trail_stop: float | None = None
        self._entry_reference = 0.0
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0 or self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        required = self.config.bar_type.spec.timedelta * self.config.slow_ema_period
        if timedelta(days=self.config.warmup_days) < required:
            raise ValueError(f"warmup_days must cover at least {required}")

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_close = self._previous_close
        self._update_indicators(bar)
        if self._exit_pending:
            self._continue_exit()
            return
        if (
            previous_close is None
            or not self.fast_ema.initialized
            or not self.slow_ema.initialized
            or self._atr_count < self.config.atr_period
            or self._has_pending_orders()
        ):
            return

        close = bar.close.as_double()
        direction = crossover_signal(
            previous_close=previous_close,
            close=close,
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
        )
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._manage_position(bar, direction=direction, is_long=True)
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self._manage_position(bar, direction=direction, is_long=False)
            return

        self._trail_stop = None
        if direction == "LONG":
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

        true_range = high - low
        if self._previous_atr_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_atr_close),
                abs(low - self._previous_atr_close),
            )
        if self._atr_count < self.config.atr_period:
            self._atr_count += 1
            self._atr_value += (true_range - self._atr_value) / self._atr_count
        else:
            period = self.config.atr_period
            self._atr_value = ((period - 1) * self._atr_value + true_range) / period
        self._previous_atr_close = close
        self._previous_close = close

    def _manage_position(self, bar: Bar, *, direction: str | None, is_long: bool) -> None:
        entry = self._average_entry_price() or self._entry_reference
        if entry <= 0.0:
            return
        _stop_price, target_price = fixed_exit_prices(
            entry_price=entry,
            is_long=is_long,
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
        )
        high = bar.high.as_double()
        low = bar.low.as_double()
        # The fixed stop (stop_price) is evaluated below scaled by 100 and latched.
        target_hit = high >= target_price if is_long else low <= target_price
        trailing_exit_hit = (
            self._trail_stop is not None
            and (low <= self._trail_stop if is_long else high >= self._trail_stop)
        )
        opposite_signal = direction == ("SHORT" if is_long else "LONG")
        stop_hit = (
            low * 100.0 <= entry * (100.0 - self.config.stop_loss_pct)
            if is_long
            else high * 100.0 >= entry * (100.0 + self.config.stop_loss_pct)
        )
        if stop_hit or trailing_exit_hit:
            # Protective exits latch until the strategy is flat with no working orders.
            self._exit_pending = True
            self._continue_exit()
            return
        if target_hit or opposite_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        self._trail_stop = next_trailing_stop(
            close=bar.close.as_double(),
            atr=self._atr_value,
            atr_multiplier=self.config.atr_multiplier,
            entry_price=entry,
            is_long=is_long,
            previous_stop=self._trail_stop,
        )

    def _continue_exit(self) -> None:
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False
            self._trail_stop = None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = price
        self._trail_stop = None
        self.submit_order(order)

    def _position_quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._previous_close = None
        self._previous_atr_close = None
        self._atr_value = 0.0
        self._atr_count = 0
        self._trail_stop = None
        self._entry_reference = 0.0
        self._exit_pending = False

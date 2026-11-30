from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def trend_state(fast_ema: float, slow_ema: float) -> str:
    """Return the PineScript bar-color state implied by the two EMAs."""
    if fast_ema > slow_ema:
        return "LONG"
    if fast_ema < slow_ema:
        return "SHORT"
    return "NEUTRAL"


def fmz_entry_signal(previous_state: str, current_state: str) -> str | None:
    """Return an entry only when the source color changes into a trend state."""
    if current_state == "LONG" and previous_state != "LONG":
        return "ENTER_LONG"
    if current_state == "SHORT" and previous_state != "SHORT":
        return "ENTER_SHORT"
    return None


def fmz_exit_levels(
    close: float,
    previous_highs: tuple[float, ...],
    atr: float,
    atr_multiplier: float,
    take_profit_percent: float,
    stop_loss_percent: float,
) -> tuple[float, float, float]:
    """Return the source trailing value, take-profit value, and stop-loss value."""
    trailing_value = close
    for high in previous_highs[-10:]:
        trailing_value = max(trailing_value, high - atr_multiplier * atr)
    take_profit = close + (close - trailing_value) * take_profit_percent / 100.0
    stop_loss = close * stop_loss_percent / 100.0
    return trailing_value, take_profit, stop_loss


def fmz_exit_signal(position: str, close: float, take_profit: float, stop_loss: float) -> str | None:
    """Apply the literal close-price comparisons from the executable source."""
    if position == "LONG":
        if close > take_profit:
            return "EXIT_TAKE_PROFIT"
        if close < stop_loss:
            return "EXIT_STOP_LOSS"
    elif position == "SHORT":
        if close < take_profit:
            return "EXIT_TAKE_PROFIT"
        if close > stop_loss:
            return "EXIT_STOP_LOSS"
    return None


class _AverageTrueRange:
    """Calculate PineScript ATR with a true-range seed and Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if self.initialized:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
            return
        self.seed.append(true_range)
        if len(self.seed) == self.period:
            self.value = sum(self.seed) / self.period
            self.initialized = True

    def reset(self) -> None:
        self.previous_close = None
        self.seed.clear()
        self.value = 0.0
        self.initialized = False


class CdcActionZoneAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ CDC action-zone ATR strategy."""

    instrument_id: InstrumentId
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    bar_type: BarType
    fast_ema_length: PositiveInt = 12
    slow_ema_length: PositiveInt = 26
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.5
    take_profit_percent: PositiveFloat = 10.0
    stop_loss_percent: PositiveFloat = 5.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class CdcActionZoneAtr(Strategy):
    """Bar-based migration of FMZ strategy 453266."""

    def __init__(self, config: CdcActionZoneAtrConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_length)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_length)
        self.atr = _AverageTrueRange(config.atr_length)
        self.previous_state = "NEUTRAL"
        self.previous_highs: deque[float] = deque(maxlen=10)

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.atr.update_raw(high, low, close)

        current_state = trend_state(self.fast_ema.value, self.slow_ema.value)
        entry_signal = fmz_entry_signal(self.previous_state, current_state)
        self.previous_state = current_state

        exit_signal = None
        if self.atr.initialized and len(self.previous_highs) == 10:
            _, take_profit, stop_loss = fmz_exit_levels(
                close,
                tuple(self.previous_highs),
                self.atr.value,
                self.config.atr_multiplier,
                self.config.take_profit_percent,
                self.config.stop_loss_percent,
            )
            exit_signal = fmz_exit_signal(self._position(), close, take_profit, stop_loss)
        self.previous_highs.append(high)

        if not trade or not self.fast_ema.initialized or not self.slow_ema.initialized:
            return
        if self._has_pending_orders():
            return
        if entry_signal == "ENTER_LONG":
            self._enter(OrderSide.BUY)
        elif entry_signal == "ENTER_SHORT":
            self._enter(OrderSide.SELL)
        elif exit_signal is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        reversing = (
            side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id)
        )
        quantity = self._managed_quantity(self._last_price, strategy_size_multiplier=2.0 if reversing else 1.0)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cdc-action-zone-atr", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cdc-action-zone-atr", instrument_id=str(self.config.instrument_id),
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
        self.atr.reset()
        self.previous_state = "NEUTRAL"
        self.previous_highs.clear()

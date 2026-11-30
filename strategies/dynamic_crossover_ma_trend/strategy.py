from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-crossover-ma-trend"


class DynamicCrossoverMaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 25
    ema_length: PositiveInt = 250
    risk_amount: PositiveFloat = 7.0
    leverage: PositiveFloat = 100.0
    warmup_days: PositiveInt = 26
    initial_capital: PositiveFloat = 100.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 100.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass
class _TradeRisk:
    side: OrderSide
    entry_price: float
    stop_price: float
    activation_price: float
    trail_offset: float
    best_price: float
    trail_active: bool = False


class DynamicCrossoverMaTrend(Strategy):
    """Trade SMA crossovers confirmed by a long EMA with bar-based risk exits.

    FMZ strategy 487999 uses 2-hour bars. It enters only while flat, closes when
    the bar touches the EMA, and maintains a fixed stop plus the Pine trailing-stop
    parameters. Pine interprets trail_points and trail_offset as tick counts, so this
    port converts both values through the instrument price increment.

    Strategy Refactor V3: the source size ``100 * leverage / close`` is expressed as
    ``order_fraction`` of ``initial_capital x leverage`` (preset 1.0 of 100 x 100) through
    the shared managed capital-fraction decision with the Runtime exposure snapshot;
    the fixed stop distance is ``risk_amount`` divided by the managed quantity. Risk
    exits (EMA touch, fixed stop, trailing stop, or a position without risk state after
    a restart) latch: cancel open orders and keep closing reduce-only until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DynamicCrossoverMaTrendConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage > 125:
            raise ValueError("leverage must be <= 125")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._long_ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._risk: _TradeRisk | None = None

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

        long_signal, short_signal, ema = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = in_position and (
            self._risk is None or self._should_exit(bar, ema, is_long=is_long)
        )
        if self._exit_pending or exit_now:
            self._risk = None
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position:
            return

        if self._has_pending():
            return
        self._risk = None
        close = bar.close.as_double()
        if long_signal:
            self._enter(OrderSide.BUY, close)
        elif short_signal:
            self._enter(OrderSide.SELL, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._long_ema.update_raw(close)

        if self._fast.initialized and self._slow.initialized:
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            self._prev_fast = fast
            self._prev_slow = slow
        else:
            return False, False, None

        if not self._long_ema.initialized:
            return False, False, None

        ema = float(self._long_ema.value)
        long_signal, short_signal = self._signals(
            prev_fast=prev_fast,
            prev_slow=prev_slow,
            fast=fast,
            slow=slow,
            close=close,
            ema=ema,
        )
        if not trade:
            return False, False, ema
        return long_signal, short_signal, ema

    @staticmethod
    def _signals(
        *,
        prev_fast: float | None,
        prev_slow: float | None,
        fast: float,
        slow: float,
        close: float,
        ema: float,
    ) -> tuple[bool, bool]:
        """Return (long_signal, short_signal) for the completed source bar."""
        if prev_fast is None or prev_slow is None:
            return False, False
        cross_up = prev_fast <= prev_slow and fast > slow
        cross_down = prev_fast >= prev_slow and fast < slow
        return cross_up and close > ema, cross_down and close < ema

    def _should_exit(self, bar: Bar, ema: float | None, *, is_long: bool) -> bool:
        if ema is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if (is_long and low <= ema) or (not is_long and high >= ema):
            return True
        if self._risk is None:
            return False
        return self._risk_exit(self._risk, high=high, low=low)

    @staticmethod
    def _risk_exit(risk: _TradeRisk, *, high: float, low: float) -> bool:
        """Advance the trailing state and return whether a protective exit fired."""
        if risk.side == OrderSide.BUY:
            if low <= risk.stop_price:
                return True
            risk.best_price = max(risk.best_price, high)
            risk.trail_active = risk.trail_active or high >= risk.activation_price
            return risk.trail_active and low <= risk.best_price - risk.trail_offset

        if high >= risk.stop_price:
            return True
        risk.best_price = min(risk.best_price, low)
        risk.trail_active = risk.trail_active or low <= risk.activation_price
        return risk.trail_active and high >= risk.best_price + risk.trail_offset

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return False

        stop_distance = float(self.config.risk_amount) / float(quantity)
        tick_size = self.instrument.price_increment.as_double()
        activation_distance = stop_distance * 3.0 * tick_size
        trail_offset = stop_distance * tick_size
        if side == OrderSide.BUY:
            stop_price = price - stop_distance
            activation_price = price + activation_distance
        else:
            stop_price = price + stop_distance
            activation_price = price - activation_distance
        self._risk = _TradeRisk(
            side=side,
            entry_price=price,
            stop_price=stop_price,
            activation_price=activation_price,
            trail_offset=trail_offset,
            best_price=price,
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._long_ema.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._risk = None
        self._exit_pending = False

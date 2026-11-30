from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-oscillation-breakout"

class DynamicOscillationBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 8
    slow_sma_length: PositiveInt = 32
    channel_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class DynamicOscillationBreakout(Strategy):
    """Long prior-channel breakouts filtered by two simple moving averages.

    The FMZ source uses daily bars, the prior 20 highs, SMA(8), SMA(32), and
    ATR(14). A long entry receives a static stop three ATR below the signal
    close. The source's ``trail_offset`` has no activation parameter, so it
    does not define an active trailing stop and the explicit stop is retained.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` replaces the former
    balance-based ``notional_fraction``). The ATR stop and the bearish SMA
    crossover close reduce-only; the ATR stop cancels open orders and latches
    (keeps closing) until actually flat with nothing pending. A long position
    without a stop level (e.g. after a restart) is closed rather than held
    unprotected.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DynamicOscillationBreakoutConfig) -> None:
        super().__init__(config)
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._atr = AverageTrueRange(
            int(config.atr_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._prior_highs: deque[float] = deque(maxlen=int(config.channel_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and (
            self._stop_price <= 0.0 or bar.low.as_double() <= self._stop_price
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                self._advance(bar, trade=True)
                return
            is_long = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        enter_long, exit_long, stop_price = signals
        if is_long and exit_long:
            self._close_all()
        elif not is_long and enter_long:
            self._stop_price = stop_price
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        """Advance indicators and return ``(enter, exit, stop_price)`` when ready."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        channel_ready = len(self._prior_highs) == int(self.config.channel_length)
        prior_high = max(self._prior_highs) if channel_ready else 0.0

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._prior_highs.append(high)
        if not (channel_ready and self._fast.initialized and self._slow.initialized and self._atr.initialized):
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        crossed_below = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and self._previous_fast >= self._previous_slow
            and fast < slow
        )
        self._previous_fast = fast
        self._previous_slow = slow
        if not trade:
            return False, False, 0.0
        enter_long = close > prior_high and fast > slow
        exit_long = crossed_below and slow > fast
        stop_price = close - float(self.config.stop_loss_atr_mult) * float(self._atr.value)
        return enter_long, exit_long, stop_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._stop_price = 0.0
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._prior_highs.clear()
        self._previous_fast = None
        self._previous_slow = None
        self._stop_price = 0.0
        self._exit_pending = False

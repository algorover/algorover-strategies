from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-cci-filtered-momentum-explosion"


def _signal_from_values(
    previous_ema: float,
    previous_sma: float,
    ema: float,
    sma: float,
    sma_momentum: float,
    fast_cci: float,
    slow_cci: float,
    rsi: float,
    rsi_threshold: float,
) -> tuple[bool, bool]:
    """Return the long and short signals for one completed source bar."""
    long_signal = (
        previous_ema <= previous_sma
        and ema > sma
        and sma_momentum > 0.0
        and fast_cci > 0.0
        and slow_cci > 0.0
        and rsi > rsi_threshold
    )
    short_signal = (
        previous_ema >= previous_sma
        and ema < sma
        and sma_momentum < 0.0
        and fast_cci < 0.0
        and slow_cci < 0.0
        and rsi < rsi_threshold
    )
    return long_signal, short_signal


class DualCciFilteredMomentumExplosionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual-CCI filtered momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 8
    sma_period: PositiveInt = 26
    momentum_period: PositiveInt = 5
    fast_cci_period: PositiveInt = 34
    slow_cci_period: PositiveInt = 55
    rsi_period: PositiveInt = 26
    rsi_threshold: PositiveFloat = 48.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class DualCciFilteredMomentumExplosion(Strategy):
    """Trade EMA/SMA crossovers confirmed by momentum, two CCIs, and RSI.

    The implementation follows the Pine source on completed daily bars. An
    opposite entry reverses the current net position. The source defines no
    stop-loss or take-profit exit, so positions persist until reversal or stop.

    Strategy Refactor V3 (2026-09-25): openings are sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``order_quantity``). A reversal closes the open position reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualCciFilteredMomentumExplosionConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        history_size = max(config.sma_period, config.fast_cci_period, config.slow_cci_period)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._sma_values: deque[float] = deque(maxlen=config.momentum_period + 1)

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if self._has_pending():
            return
        if long_signal:
            self._open(OrderSide.BUY, bar.close.as_double())
        elif short_signal:
            self._open(OrderSide.SELL, bar.close.as_double())

    def _advance(self, close: float) -> tuple[bool, bool]:
        previous_ema = self.ema.value if self.ema.initialized else None
        previous_sma = self._sma_values[-1] if self._sma_values else None

        self.ema.update_raw(close)
        self.rsi.update_raw(close)
        self._closes.append(close)
        sma = self._simple_average(self.config.sma_period)
        if sma is not None:
            self._sma_values.append(sma)

        if (
            previous_ema is None
            or previous_sma is None
            or not self.ema.initialized
            or not self.rsi.initialized
            or len(self._sma_values) <= self.config.momentum_period
        ):
            return False, False
        fast_cci = self._cci(self.config.fast_cci_period)
        slow_cci = self._cci(self.config.slow_cci_period)
        if fast_cci is None or slow_cci is None:
            return False, False

        sma_momentum = self._sma_values[-1] - self._sma_values[0]
        return _signal_from_values(
            previous_ema=previous_ema,
            previous_sma=previous_sma,
            ema=self.ema.value,
            sma=self._sma_values[-1],
            sma_momentum=sma_momentum,
            fast_cci=fast_cci,
            slow_cci=slow_cci,
            rsi=self.rsi.value,
            rsi_threshold=float(self.config.rsi_threshold),
        )

    def _simple_average(self, period: int) -> float | None:
        if len(self._closes) < period:
            return None
        values = list(self._closes)[-period:]
        return sum(values) / period

    def _cci(self, period: int) -> float | None:
        if len(self._closes) < period:
            return None
        values = list(self._closes)[-period:]
        mean = sum(values) / period
        mean_deviation = sum(abs(value - mean) for value in values) / period
        if mean_deviation == 0.0:
            return 0.0
        return (values[-1] - mean) / (0.015 * mean_deviation)

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        """Size one opening order from the Runtime exposure snapshot."""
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
        self._exit_pending = False
        self._deferred_entry = None
        self.ema.reset()
        self.rsi.reset()
        self._closes.clear()
        self._sma_values.clear()

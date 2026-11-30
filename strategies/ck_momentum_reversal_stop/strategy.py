from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _CkSignalTracker:
    """Track the two CK stop lines and return one-bar reversal signals.

    The return tuple is ``(long_signal, short_signal)``. The source calls the
    second price window a low stop but deliberately applies it to bar highs.
    """

    def __init__(
        self,
        hi_period: int,
        hi_smoothing: int,
        lo_period: int,
        lo_smoothing: int,
        hi_multiplier: float,
        lo_multiplier: float,
        reverse_signals: bool,
    ) -> None:
        self._highs_for_hi = deque(maxlen=hi_period)
        self._highs_for_lo = deque(maxlen=lo_period)
        self._first_high_stops = deque(maxlen=hi_smoothing)
        self._first_low_stops = deque(maxlen=lo_smoothing)
        self._hi_multiplier = hi_multiplier
        self._lo_multiplier = lo_multiplier
        self._reverse_signals = reverse_signals
        self._previous_stop_short: float | None = None
        self._previous_stop_long: float | None = None
        self._state = 0

    def update(
        self,
        high: float,
        hi_atr: float | None,
        lo_atr: float | None,
    ) -> tuple[bool, bool]:
        self._highs_for_hi.append(high)
        self._highs_for_lo.append(high)
        if hi_atr is None or lo_atr is None:
            return False, False

        first_high_stop = max(self._highs_for_hi) - self._hi_multiplier * hi_atr
        first_low_stop = min(self._highs_for_lo) + self._lo_multiplier * lo_atr
        self._first_high_stops.append(first_high_stop)
        self._first_low_stops.append(first_low_stop)
        stop_short = max(self._first_high_stops)
        stop_long = min(self._first_low_stops)

        if self._previous_stop_short is None or self._previous_stop_long is None:
            self._previous_stop_short = stop_short
            self._previous_stop_long = stop_long
            return False, False

        moving_down = (
            stop_short < self._previous_stop_short
            and stop_long < self._previous_stop_long
        )
        moving_up = (
            stop_short > self._previous_stop_short
            and stop_long > self._previous_stop_long
        )
        previous_state = self._state
        if moving_down:
            self._state = -1
        elif moving_up:
            self._state = 1

        if self._reverse_signals:
            long_signal = moving_down and previous_state == 1
            short_signal = moving_up and previous_state == -1
        else:
            long_signal = moving_up and previous_state == -1
            short_signal = moving_down and previous_state == 1

        self._previous_stop_short = stop_short
        self._previous_stop_long = stop_long
        return long_signal, short_signal

    def reset(self) -> None:
        self._highs_for_hi.clear()
        self._highs_for_lo.clear()
        self._first_high_stops.clear()
        self._first_low_stops.clear()
        self._previous_stop_short = None
        self._previous_stop_long = None
        self._state = 0


class CkMomentumReversalStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    hi_period: PositiveInt = 9
    hi_atr_multiplier: PositiveFloat = 1.0
    hi_smoothing: PositiveInt = 7
    lo_period: PositiveInt = 9
    lo_atr_multiplier: PositiveFloat = 1.0
    lo_smoothing: PositiveInt = 5
    reverse_signals: bool = False
    warmup_days: PositiveInt = 3


class CkMomentumReversalStop(Strategy):
    """Trade CK stop-line state reversals on hourly bars.

    This preserves FMZ 433451, including its use of highs for both initial
    stop windows. The source has no separate stop-loss or take-profit order;
    an opposite reversal signal closes the current position and enters the
    other side at the configured ten-percent equity allocation.
    """

    def __init__(self, config: CkMomentumReversalStopConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.hi_atr = AverageTrueRange(
            config.hi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.lo_atr = AverageTrueRange(
            config.lo_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._signals = _CkSignalTracker(
            hi_period=config.hi_period,
            hi_smoothing=config.hi_smoothing,
            lo_period=config.lo_period,
            lo_smoothing=config.lo_smoothing,
            hi_multiplier=float(config.hi_atr_multiplier),
            lo_multiplier=float(config.lo_atr_multiplier),
            reverse_signals=config.reverse_signals,
        )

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.hi_atr.update_raw(high, low, close)
        self.lo_atr.update_raw(high, low, close)
        hi_atr = self.hi_atr.value if self.hi_atr.initialized else None
        lo_atr = self.lo_atr.value if self.lo_atr.initialized else None
        return self._signals.update(high, hi_atr, lo_atr)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
                strategy_slug="ck-momentum-reversal-stop", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="ck-momentum-reversal-stop", instrument_id=str(self.config.instrument_id),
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
        self.hi_atr.reset()
        self.lo_atr.reset()
        self._signals.reset()

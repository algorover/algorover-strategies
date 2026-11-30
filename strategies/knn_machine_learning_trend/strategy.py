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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "knn-machine-learning-trend"


class KnnMachineLearningTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_ma_length: PositiveInt = 5
    target_rma_length: PositiveInt = 5
    closest_values: PositiveInt = 3
    smoothing_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class KnnMachineLearningTrend(Strategy):
    """Trade turns in a KNN-smoothed HL2 series.

    The default path reproduces the FMZ inputs: SMA(HL2, 5) is compared with
    RMA(close, 5), the three nearest values are selected from the previous 30
    bars, and their mean is smoothed with WMA(5). A rising turn enters long and
    a falling turn enters short. The source defines no stop or take profit.
    The kNN is computed on-line from the bar stream; no model file or external data.
    ``smoothing_period`` is retained because it is a source numeric input, but
    the source uses it only for plots and a prediction branch that never enters
    the trading conditions.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A turn against an open position closes it
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The added ``stop_loss_pct`` (not in the source) closes when a completed bar
    breaches that distance from the actual average entry (so it also covers a restart);
    a net position without a strategy position record is closed. Risk exits latch until
    flat with nothing pending.
    """

    def __init__(self, config: KnnMachineLearningTrendConfig) -> None:
        super().__init__(config)
        if config.price_ma_length < 2 or config.target_rma_length < 2:
            raise ValueError("moving-average lengths must be at least 2")
        if config.closest_values < 2 or config.closest_values > 200:
            raise ValueError("closest_values must be between 2 and 200")
        if config.smoothing_period < 2 or config.smoothing_period > 500:
            raise ValueError("smoothing_period must be between 2 and 500")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._window_size = max(int(config.closest_values), 30)
        self._hl2_values: deque[float] = deque(maxlen=int(config.price_ma_length))
        self._close_values: deque[float] = deque(maxlen=int(config.target_rma_length))
        self._price_history: deque[float] = deque(maxlen=self._window_size)
        self._knn_history: deque[float] = deque(maxlen=5)
        self._classifier_history: deque[float] = deque(maxlen=3)
        self._target_rma: float | None = None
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
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return

        close = bar.close.as_double()
        if signal > 0 and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal < 0 and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _advance(self, bar: Bar) -> int:
        """Advance one bar and return 1, -1, or 0 for a new turning point."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._hl2_values.append((high + low) / 2.0)
        self._close_values.append(close)

        price_value = self._sma(self._hl2_values, int(self.config.price_ma_length))
        target_value = self._update_target_rma(close)
        if price_value is None or target_value is None:
            return 0

        prior_values = list(self._price_history)
        self._price_history.append(price_value)
        if len(prior_values) < int(self.config.closest_values):
            return 0

        nearest = sorted(prior_values, key=lambda value: abs(target_value - value))[
            : int(self.config.closest_values)
        ]
        knn_value = sum(nearest) / len(nearest)
        self._knn_history.append(knn_value)
        classifier = self._wma(self._knn_history, 5)
        if classifier is None:
            return 0

        self._classifier_history.append(classifier)
        if len(self._classifier_history) < 3:
            return 0
        previous_two, previous, current = self._classifier_history
        return self._turn_signal(previous_two, previous, current)

    @staticmethod
    def _turn_signal(previous_two: float, previous: float, current: float) -> int:
        """Return the FMZ direction for a three-point local turn."""
        if previous < current and previous <= previous_two:
            return 1
        if previous > current and previous >= previous_two:
            return -1
        return 0

    def _update_target_rma(self, close: float) -> float | None:
        """Update Pine-compatible RMA and return its current value when ready."""
        length = int(self.config.target_rma_length)
        if self._target_rma is None:
            if len(self._close_values) < length:
                return None
            self._target_rma = sum(self._close_values) / length
        else:
            self._target_rma = (self._target_rma * (length - 1) + close) / length
        return self._target_rma

    @staticmethod
    def _sma(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        return sum(values) / length

    @staticmethod
    def _wma(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        weights = range(1, length + 1)
        return sum(value * weight for value, weight in zip(values, weights)) / sum(weights)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._hl2_values.clear()
        self._close_values.clear()
        self._price_history.clear()
        self._knn_history.clear()
        self._classifier_history.clear()
        self._target_rma = None
        self._exit_pending = False
        self._deferred_entry = None

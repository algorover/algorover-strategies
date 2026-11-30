from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-average-directional-movement-index-moving-average-crossover-strategy"


class WilderRma:
    """Calculate Pine Script's RMA after a full simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the initialized RMA, if available."""
        if value is None:
            return None
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineWma:
    """Calculate Pine Script's linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        """Return the current WMA after the source window is full."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(weight * item for weight, item in enumerate(self.values, start=1)) / self.denominator


class PineDoubleSmoothedDmi:
    """Reproduce the source's double-smoothed true range, DI, and ADX flow."""

    def __init__(self, di_period: int, adx_period: int) -> None:
        self.atr = WilderRma(di_period)
        self.true_range = WilderRma(di_period)
        self.plus_movement = WilderRma(di_period)
        self.minus_movement = WilderRma(di_period)
        self.adx = WilderRma(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.last_plus_di: float | None = None
        self.last_minus_di: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` when every source RMA is initialized."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            upward = high - self.previous_high  # type: ignore[operator]
            downward = self.previous_low - low  # type: ignore[operator]
            plus_dm = upward if upward > downward and upward > 0.0 else 0.0
            minus_dm = downward if downward > upward and downward > 0.0 else 0.0

        atr = self.atr.update(true_range)
        smoothed_range = self.true_range.update(atr)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        if smoothed_range != 0.0:
            self.last_plus_di = 100.0 * smoothed_plus / smoothed_range
            self.last_minus_di = 100.0 * smoothed_minus / smoothed_range
        if self.last_plus_di is None or self.last_minus_di is None:
            return None

        directional_sum = self.last_plus_di + self.last_minus_di
        dx = 100.0 * abs(self.last_plus_di - self.last_minus_di) / max(directional_sum, 1.0)
        adx = self.adx.update(dx)
        if adx is None:
            return None
        return self.last_plus_di, self.last_minus_di, adx


class SignalEngine:
    """Evaluate the source long-only ADX and DI conditions on completed bars."""

    def __init__(self, ma_length: int, di_length: int, adx_smoothing: int, adx_threshold: float) -> None:
        self.moving_average = PineWma(ma_length)
        self.dmi = PineDoubleSmoothedDmi(di_length, adx_smoothing)
        self.adx_threshold = adx_threshold

    def update(self, high: float, low: float, close: float) -> str | None:
        """Return ``ENTER_LONG``, ``CLOSE_LONG``, or no action for one bar."""
        self.moving_average.update(close)
        values = self.dmi.update(high, low, close)
        if values is None:
            return None
        plus_di, minus_di, adx = values
        if adx > self.adx_threshold and plus_di > minus_di:
            return "ENTER_LONG"
        if adx > self.adx_threshold and plus_di < minus_di:
            return "CLOSE_LONG"
        return None


class MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 443106."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 50
    di_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_threshold: PositiveFloat = 15.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategy(Strategy):
    """Bar-based migration of the FMZ ADX and DI long-only strategy.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 100%
    account-balance allocation). The source has no loss exit, so ``stop_loss_pct`` closes
    when a completed bar low breaches that distance below the actual average entry (also
    after a restart); a net position without a strategy position record is closed. Risk
    exits latch until flat with nothing pending.
    """

    def __init__(
        self,
        config: MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig,
    ) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False

    def _new_signal_engine(self) -> SignalEngine:
        """Build an empty signal engine from the immutable strategy config."""
        return SignalEngine(
            ma_length=self.config.ma_length,
            di_length=self.config.di_length,
            adx_smoothing=self.config.adx_smoothing,
            adx_threshold=self.config.adx_threshold,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        action = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if action is None or self._has_pending():
            return
        if action == "CLOSE_LONG":
            if is_long:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long:
            self._submit_long_entry(bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update indicators from one source bar and return its resulting action."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_long_entry(self, close: float) -> None:
        """Submit a long market entry sized by the managed capital-fraction decision."""
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._exit_pending = False

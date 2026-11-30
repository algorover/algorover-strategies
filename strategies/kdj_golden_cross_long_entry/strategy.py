from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kdj-golden-cross-long-entry"


class KdjGoldenCrossLongEntryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric inputs of the FMZ Pine strategy.

    The legacy fixed one-unit ``order_quantity`` is replaced by managed sizing:
    ``initial_capital * leverage * order_fraction`` opening notional, capped by
    Runtime current equity. ``stop_loss_pct`` is an added loss exit because the
    source stop input is inactive.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 9
    signal: PositiveInt = 3
    profit_margin: PositiveFloat = 1.20
    stop_loss_margin: PositiveFloat = 0.98
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _KdjState:
    """Calculate the source K, D, and J values with Pine BCWSMA seeding."""

    def __init__(self, period: int, signal: int) -> None:
        self.period = period
        self.signal = signal
        self.highs: deque[float] = deque(maxlen=period)
        self.lows: deque[float] = deque(maxlen=period)
        self.k: float | None = None
        self.d: float | None = None
        self.j: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self.highs) == self.period and self.j is not None

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Update one bar and return the new ``(K, D, J)`` tuple when defined."""
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.period:
            return None
        highest = max(self.highs)
        lowest = min(self.lows)
        if highest == lowest:
            # Pine propagates the undefined RSV through this bar and reseeds later.
            self.k = None
            self.d = None
            self.j = None
            return None
        rsv = 100.0 * (close - lowest) / (highest - lowest)
        self.k = self._bcwsma(rsv, self.k)
        self.d = self._bcwsma(self.k, self.d)
        self.j = 3.0 * self.k - 2.0 * self.d
        return self.k, self.d, self.j

    def _bcwsma(self, value: float, previous: float | None) -> float:
        prior = 0.0 if previous is None else previous
        return (value + (self.signal - 1) * prior) / self.signal

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.k = None
        self.d = None
        self.j = None


class KdjGoldenCrossLongEntry(Strategy):
    """Long-only KDJ golden-cross strategy ported from FMZ strategy 440679.

    The source enters when J crosses above D and exits while J is above 100.
    Its profit and stop inputs are retained for configuration compatibility,
    but the corresponding Pine exit statement is commented out and inactive.
    An added ``stop_loss_pct`` stop from the actual average fill latches a
    reduce-only exit until the account is flat with no pending orders.
    """

    def __init__(self, config: KdjGoldenCrossLongEntryConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.stop_loss_margin < 0.01:
            raise ValueError("stop_loss_margin must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.kdj = _KdjState(int(config.period), int(config.signal))
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_d = self.kdj.d
        previous_j = self.kdj.j
        values = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before signal readiness and pending-order checks.
        if self._exit_pending or (is_long and self._stop_breached(bar.low.as_double())):
            self._latch_risk_exit(is_long)
            return
        if values is None or previous_d is None or previous_j is None or self._has_pending():
            return
        _, current_d, current_j = values

        if is_long and self._is_exit(current_j):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and self._is_long_entry(
            previous_d,
            previous_j,
            current_d,
            current_j,
        ):
            self._enter_long(bar.close.as_double())

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, low: float) -> bool:
        """Return whether the completed bar traded through the entry-price stop."""
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    @staticmethod
    def _is_long_entry(
        previous_d: float,
        previous_j: float,
        current_d: float,
        current_j: float,
    ) -> bool:
        """Return whether Pine ``crossunder(D, J)`` entered a long position."""
        return previous_d >= previous_j and current_d < current_j

    @staticmethod
    def _is_exit(current_j: float) -> bool:
        """Return whether the source closes its long position at J above 100."""
        return current_j > 100.0

    def _update(self, bar: Bar) -> tuple[float, float, float] | None:
        return self.kdj.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self.kdj.reset()
        self._exit_pending = False

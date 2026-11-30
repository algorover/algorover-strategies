from __future__ import annotations

import math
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


STRATEGY_SLUG = "p-signal-reversal-strategy"


def approximate_erf(value: float) -> float:
    """Return the source strategy's Horner approximation of the Gaussian error function."""
    term = 1.0 / (1.0 + 0.5 * abs(value))
    answer = 1.0 - term * math.exp(
        -value * value
        - 1.26551223
        + term
        * (
            1.00002368
            + term
            * (
                0.37409196
                + term
                * (
                    0.09678418
                    + term
                    * (
                        -0.18628806
                        + term
                        * (
                            0.27886807
                            + term
                            * (
                                -1.13520398
                                + term
                                * (
                                    1.48851587
                                    + term * (-0.82215223 + term * 0.17087277)
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    return answer if value >= 0.0 else -answer


class PSignalState:
    """Calculate the source P-signal and return a reversal side for each closed bar."""

    def __init__(self, *, cardinality: int, delta_erf: float) -> None:
        if cardinality < 4 or cardinality > 200:
            raise ValueError("cardinality must be between 4 and 200")
        if delta_erf < 0.0 or delta_erf > 1.0:
            raise ValueError("delta_erf must be between 0 and 1")
        self.cardinality = cardinality
        self.delta_erf = delta_erf
        self.interval_count = cardinality - 1
        self.changes: deque[float] = deque(maxlen=self.interval_count)
        self.point_signals: deque[float] = deque(maxlen=self.interval_count)
        self._previous_ohlc4: float | None = None
        self._previous_p_signal: float | None = None

    def update(self, *, open_: float, high: float, low: float, close: float) -> str | None:
        """Add one OHLC bar and return LONG, SHORT, or None after all windows are ready."""
        ohlc4 = (open_ + high + low + close) / 4.0
        if self._previous_ohlc4 is None:
            self._previous_ohlc4 = ohlc4
            return None

        self.changes.append(ohlc4 - self._previous_ohlc4)
        self._previous_ohlc4 = ohlc4
        if len(self.changes) < self.interval_count:
            return None

        mean = sum(self.changes) / self.interval_count
        variance = sum((value - mean) ** 2 for value in self.changes) / self.interval_count
        standard_deviation = math.sqrt(variance)
        if standard_deviation > 0.0:
            point_signal = approximate_erf(mean / standard_deviation / math.sqrt(2.0))
        else:
            point_signal = float((mean > 0.0) - (mean < 0.0))
        self.point_signals.append(point_signal)
        if len(self.point_signals) < self.interval_count:
            return None

        p_signal = sum(self.point_signals) / self.interval_count
        previous = self._previous_p_signal
        self._previous_p_signal = p_signal
        if previous is None:
            return None

        direction = float((p_signal > previous) - (p_signal < previous))
        if p_signal > self.delta_erf and direction < 0.0:
            return "SHORT"
        if p_signal < -self.delta_erf and direction > 0.0:
            return "LONG"
        return None

    def reset(self) -> None:
        """Clear all rolling values so the next bar starts a fresh signal history."""
        self.changes.clear()
        self.point_signals.clear()
        self._previous_ohlc4 = None
        self._previous_p_signal = None


class PSignalReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 440338 inputs and execution settings for source one-hour bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    cardinality: PositiveInt = 4
    delta_erf: float = 0.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.336e-05


class PSignalReversalStrategy(Strategy):
    """Faithful FMZ 440338 P-signal reversal strategy.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed ``quantity``
    of 1 HYPE, mapped to ``order_fraction`` from the benchmark-window median close at the
    original venue leverage 10). An opposite signal closes reduce-only first and opens the
    new side only in ``on_position_closed`` once flat with nothing pending (the source sent
    one double-quantity reversing order). The source has no exits besides reversals, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position record
    is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PSignalReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = PSignalState(
            cardinality=config.cardinality,
            delta_erf=config.delta_erf,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signal = self.signals.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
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
        if signal is None or self._has_pending():
            return

        # Same-side signals are ignored; an opposite signal reverses close-first.
        close = bar.close.as_double()
        if signal == "LONG" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal == "SHORT" and not is_short:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self._exit_pending = False
        self._deferred_entry = None

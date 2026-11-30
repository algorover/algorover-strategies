from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


STRATEGY_SLUG = "smi-momentum-crossover"
SignalSide = Literal[-1, 0, 1]


class RollingSma:
    """Calculate a simple average over the latest finite source values."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        # Pine's ta.sma ignores unavailable observations in its source series.
        if value is None:
            return self.value
        self._values.append(value)
        if len(self._values) == self.period:
            self.value = sum(self._values) / self.period
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class SourceSmi:
    """Reproduce the source close-range oscillator and its two SMA stages."""

    def __init__(self, length: int, k_period: int, d_period: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self._closes: deque[float] = deque(maxlen=length)
        self._smi_average = RollingSma(k_period)
        self._signal_average = RollingSma(d_period)
        self.smi: float | None = None
        self.signal: float | None = None

    @property
    def initialized(self) -> bool:
        return self.smi is not None and self.signal is not None

    def update(self, close: float) -> None:
        self._closes.append(close)
        if len(self._closes) < self.length:
            return
        highest = max(self._closes)
        lowest = min(self._closes)
        price_range = highest - lowest
        distance = None
        if price_range != 0.0:
            midpoint = (highest + lowest) / 2.0
            distance = (close - midpoint) / price_range * 100.0
        self.smi = self._smi_average.update(distance)
        self.signal = self._signal_average.update(self.smi)

    def reset(self) -> None:
        self._closes.clear()
        self._smi_average.reset()
        self._signal_average.reset()
        self.smi = None
        self.signal = None


def crossover_signal(
    *,
    previous_smi: float,
    previous_signal: float,
    smi: float,
    signal: float,
) -> SignalSide:
    """Return 1 or -1 for Pine-compatible crosses, otherwise return zero."""
    if smi > signal and previous_smi <= previous_signal:
        return 1
    if smi < signal and previous_smi >= previous_signal:
        return -1
    return 0


class SmiMomentumCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 458036."""

    instrument_id: InstrumentId
    bar_type: BarType
    smi_length: PositiveInt = 8
    smi_k: PositiveInt = 6
    smi_d: PositiveInt = 6
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.5e-05


class SmiMomentumCrossoverStrategy(Strategy):
    """One-hour SMI crossover strategy with source reversal behavior.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed quantity
    of 1 unit maps to ``order_fraction`` 6.1133e-05 at venue leverage 10 (median daily close
    61.133 USDT of HYPEUSDT over the 2026-05-22..2026-08-20 benchmark window). A reversal
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    flat with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry, then latches until flat with nothing pending; a position without a
    strategy record is closed the same way.
    """

    def __init__(self, config: SmiMomentumCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.indicator = SourceSmi(config.smi_length, config.smi_k, config.smi_d)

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
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        target = self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if target == 0 or (target == 1 and is_long) or (target == -1 and is_short):
            return
        if self._has_pending():
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if is_long or is_short:
            # The source reversed in one order; V3 closes reduce-only first and opens the
            # new side only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> SignalSide:
        previous_smi = self.indicator.smi
        previous_signal = self.indicator.signal
        self.indicator.update(bar.close.as_double())
        if (
            not allow_orders
            or previous_smi is None
            or previous_signal is None
            or not self.indicator.initialized
        ):
            return 0

        assert self.indicator.smi is not None
        assert self.indicator.signal is not None
        return crossover_signal(
            previous_smi=previous_smi,
            previous_signal=previous_signal,
            smi=self.indicator.smi,
            signal=self.indicator.signal,
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self.indicator.reset()
        self._exit_pending = False
        self._deferred_entry = None

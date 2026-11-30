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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "reversal-rsi-trend-tracking-etf-trading-strategy"


class SourceEma:
    """Calculate Pine's recursive EMA seeded by the first source value."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def long_entry_signal(
    *,
    close: float,
    ema: float,
    rsi_values: tuple[float, float, float, float],
    todays_min_rsi: float,
    day3_rsi_max: float,
) -> bool:
    """Return the source's strict long-only reversal entry condition."""
    day3, day2, day1, current = rsi_values
    return (
        close > ema
        and day3 < day3_rsi_max
        and current < todays_min_rsi
        and current < day1 < day2 < day3
    )


def exit_crossover(previous_rsi: float, current_rsi: float, exit_rsi: float) -> bool:
    """Return whether RSI crossed strictly above the source exit threshold."""
    return previous_rsi <= exit_rsi < current_rsi


class ReversalRsiTrendTrackingEtfTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 439643."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    todays_min_rsi: float = 10.0
    day3_rsi_max: float = 60.0
    exit_rsi: float = 70.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.34e-05


class ReversalRsiTrendTrackingEtfTradingStrategy(Strategy):
    """Long-only RSI reversal strategy with the source 200-bar EMA trend gate.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    one-unit ``quantity``); entries wait while orders are pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from the
    actual average entry (also after a restart); a net long without a strategy position
    record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: ReversalRsiTrendTrackingEtfTradingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_length,
            ma_type=MovingAverageType.WILDER,
        )
        self.ema = SourceEma(200)
        self._rsi_values: deque[float] = deque(maxlen=4)
        self._exit_pending = False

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
        close = bar.close.as_double()
        ema = self.ema.update(close)
        self.rsi.update_raw(close)
        if not self.rsi.initialized:
            return

        current_rsi = self.rsi.value * 100.0
        previous_rsi = self._rsi_values[-1] if self._rsi_values else None
        self._rsi_values.append(current_rsi)
        if not allow_orders:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return

        if previous_rsi is not None and exit_crossover(
            previous_rsi,
            current_rsi,
            self.config.exit_rsi,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        if len(self._rsi_values) == 4 and long_entry_signal(
            close=close,
            ema=ema,
            rsi_values=tuple(self._rsi_values),
            todays_min_rsi=self.config.todays_min_rsi,
            day3_rsi_max=self.config.day3_rsi_max,
        ):
            self._submit_long_entry(close)

    def _submit_long_entry(self, price: float) -> None:
        """Submit one market entry under Pine's default no-pyramiding behavior."""
        if self.portfolio.is_net_long(self.config.instrument_id) or self._has_pending():
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
        entry = self._average_entry()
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.ema.reset()
        self._rsi_values.clear()
        self._exit_pending = False

from __future__ import annotations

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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ema-crossover"


def percent_stop_breached(*, average_entry: float, low: float, stop_loss_pct: float) -> bool:
    """Long stop: the completed bar low trades stop_loss_pct below the average fill."""
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder state for completed values."""
    return previous is not None and previous >= level and current < level


def update_ema(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-style EMA value, seeded by the first observation."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def source_signals(
    *,
    close: float,
    ema_fast: float,
    ema_medium: float,
    ema_slow: float,
    previous_rsi: float | None,
    current_rsi: float,
    rsi_medium_level: float,
    rsi_overbought_level: float,
    previous_fast_minus_medium: float | None,
) -> tuple[bool, bool]:
    """Return the source entry and exit decisions for one completed bar."""
    entry = (
        close > ema_fast
        and close > ema_medium
        and close > ema_slow
        and current_rsi >= rsi_medium_level
        and current_rsi < rsi_overbought_level
    )
    exit_on_ema = crossed_below(previous_fast_minus_medium, ema_fast - ema_medium, 0.0)
    exit_on_rsi = crossed_below(previous_rsi, current_rsi, rsi_medium_level)
    return entry, exit_on_ema or exit_on_rsi


class RsiEmaCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 26
    rsi_oversold_level: PositiveFloat = 30.0
    rsi_overbought_level: PositiveFloat = 70.0
    rsi_medium_level: PositiveFloat = 42.0
    ema_fast_period: PositiveInt = 17
    ema_medium_period: PositiveInt = 35
    ema_slow_period: PositiveInt = 142
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.006113
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0086


class RsiEmaCrossoverStrategy(Strategy):
    """Long-only hourly implementation of FMZ strategy 430126.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size`` target; signal exits and shutdown close the actual position
    reduce-only; an added ``stop_loss_pct`` from the average fill (also covering
    a restarted position) latches reduce-only closes.
    """

    def __init__(self, config: RsiEmaCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if not (
            config.rsi_oversold_level
            < config.rsi_medium_level
            < config.rsi_overbought_level
        ):
            raise ValueError("RSI levels must be ordered from oversold to overbought")
        if not (
            config.ema_fast_period
            < config.ema_medium_period
            < config.ema_slow_period
        ):
            raise ValueError("EMA periods must be ordered from fast to slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.ema_fast: float | None = None
        self.ema_medium: float | None = None
        self.ema_slow: float | None = None
        self.previous_rsi: float | None = None
        self.previous_fast_minus_medium: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        entry_signal, exit_signal = self._update_signal_state(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            average_entry = self._average_entry()
            if average_entry is None or percent_stop_breached(
                average_entry=average_entry,
                low=bar.low.as_double(),
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                self._latch_exit(True)
                return
        if not self.rsi.initialized or self._has_pending():
            return

        if exit_signal and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True, tags=["EXIT"])
        elif entry_signal and not is_long:
            self._enter_long(bar.close.as_double())

    def _update_signal_state(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return entry and exit signals for the bar."""
        close = bar.close.as_double()
        self.ema_fast = update_ema(self.ema_fast, close, self.config.ema_fast_period)
        self.ema_medium = update_ema(self.ema_medium, close, self.config.ema_medium_period)
        self.ema_slow = update_ema(self.ema_slow, close, self.config.ema_slow_period)
        self.rsi.update_raw(close)

        entry_signal = False
        exit_signal = False
        if self.rsi.initialized:
            current_rsi = self.rsi.value * 100.0
            entry_signal, exit_signal = source_signals(
                close=close,
                ema_fast=self.ema_fast,
                ema_medium=self.ema_medium,
                ema_slow=self.ema_slow,
                previous_rsi=self.previous_rsi,
                current_rsi=current_rsi,
                rsi_medium_level=self.config.rsi_medium_level,
                rsi_overbought_level=self.config.rsi_overbought_level,
                previous_fast_minus_medium=self.previous_fast_minus_medium,
            )
            self.previous_rsi = current_rsi

        self.previous_fast_minus_medium = self.ema_fast - self.ema_medium
        return entry_signal, exit_signal

    def _enter_long(self, price: float) -> None:
        """Submit one managed-size long opening from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
            tags=["LONG"],
        )
        self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.ema_fast = None
        self.ema_medium = None
        self.ema_slow = None
        self.previous_rsi = None
        self.previous_fast_minus_medium = None
        self._exit_pending = False

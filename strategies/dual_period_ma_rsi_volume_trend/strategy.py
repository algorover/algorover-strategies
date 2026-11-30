from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-period-ma-rsi-volume-trend"


def rolling_sma(values: list[float] | tuple[float, ...], period: int) -> float | None:
    """Return an SMA only when the supplied window contains a full period."""
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def crossed_below(
    previous_value: float | None,
    previous_level: float | None,
    current_value: float,
    current_level: float,
) -> bool:
    """Return Pine-compatible crossunder state for two completed series."""
    return (
        previous_value is not None
        and previous_level is not None
        and current_value < current_level
        and previous_value >= previous_level
    )


def source_signals(
    *,
    close: float,
    short_ma: float,
    long_ma: float,
    previous_close: float | None,
    previous_long_ma: float | None,
    rsi: float,
    rsi_average: float,
    previous_rsi: float | None,
    previous_rsi_average: float | None,
    volume: float,
    volume_average: float,
) -> tuple[bool, bool]:
    """Return the source entry and exit decisions for one completed bar."""
    enter_long = close > short_ma and rsi > rsi_average and volume > volume_average
    exit_long = crossed_below(previous_close, previous_long_ma, close, long_ma) or crossed_below(
        previous_rsi,
        previous_rsi_average,
        rsi,
        rsi_average,
    )
    return enter_long, exit_long


class DualPeriodMaRsiVolumeTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_period: PositiveInt = 21
    long_ma_period: PositiveInt = 55
    rsi_period: PositiveInt = 13
    rsi_average_period: PositiveInt = 13
    volume_ma_period: PositiveInt = 21
    warmup_days: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2232


class DualPeriodMaRsiVolumeTrendStrategy(Strategy):
    """Daily bar-close implementation of FMZ strategy 477551.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and only while flat with nothing pending. Exits close the
    actual position reduce-only. The added ``stop_loss_pct`` loss exit (not in the
    source) closes when a completed bar low breaches the percentage below the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; after a stop, entry waits until the entry condition turns false once.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replacing the fixed 1-unit
    trade_size, cache-based position/pending state, stop_loss_pct loss exit, exit latch,
    re-entry block after a stop and reduce-only close on stop.
    """

    def __init__(self, config: DualPeriodMaRsiVolumeTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=max(config.short_ma_period, config.long_ma_period))
        self._volumes: deque[float] = deque(maxlen=config.volume_ma_period)
        self._rsi_values: deque[float] = deque(maxlen=config.rsi_average_period)
        self._previous_close: float | None = None
        self._previous_long_ma: float | None = None
        self._previous_rsi: float | None = None
        self._previous_rsi_average: float | None = None
        self._exit_pending = False
        self._entry_blocked = False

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

        enter_long, exit_long = self._update_signal_state(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and self._stop_hit(bar.low.as_double()):
            self._exit_pending = True
            self._entry_blocked = True
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if enter_long is None or self._has_pending():
            return
        if self._entry_blocked and not enter_long:
            self._entry_blocked = False

        if is_long:
            if exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not self._entry_blocked:
            self._enter(bar.close.as_double())

    def _update_signal_state(self, bar: Bar) -> tuple[bool | None, bool | None]:
        """Update all completed-bar series and return signals when every series is ready."""
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self.rsi.update_raw(close)

        short_ma = rolling_sma(tuple(self._closes), self.config.short_ma_period)
        long_ma = rolling_sma(tuple(self._closes), self.config.long_ma_period)
        volume_average = rolling_sma(tuple(self._volumes), self.config.volume_ma_period)
        current_rsi: float | None = None
        rsi_average: float | None = None
        if self.rsi.initialized:
            current_rsi = self.rsi.value * 100.0
            self._rsi_values.append(current_rsi)
            rsi_average = rolling_sma(tuple(self._rsi_values), self.config.rsi_average_period)

        signals: tuple[bool | None, bool | None] = (None, None)
        if (
            short_ma is not None
            and long_ma is not None
            and volume_average is not None
            and current_rsi is not None
            and rsi_average is not None
        ):
            signals = source_signals(
                close=close,
                short_ma=short_ma,
                long_ma=long_ma,
                previous_close=self._previous_close,
                previous_long_ma=self._previous_long_ma,
                rsi=current_rsi,
                rsi_average=rsi_average,
                previous_rsi=self._previous_rsi,
                previous_rsi_average=self._previous_rsi_average,
                volume=volume,
                volume_average=volume_average,
            )

        self._previous_close = close
        self._previous_long_ma = long_ma
        if current_rsi is not None:
            self._previous_rsi = current_rsi
            self._previous_rsi_average = rsi_average
        return signals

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                    tags=["ENTER_LONG"],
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._closes.clear()
        self._volumes.clear()
        self._rsi_values.clear()
        self._previous_close = None
        self._previous_long_ma = None
        self._previous_rsi = None
        self._previous_rsi_average = None
        self._exit_pending = False
        self._entry_blocked = False

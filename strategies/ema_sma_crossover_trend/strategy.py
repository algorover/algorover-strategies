from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-crossover-trend"


def _crossed_above(
    previous_fast: float | None,
    previous_slow: float | None,
    current_fast: float,
    current_slow: float,
) -> bool:
    """Return whether the fast value crossed strictly above the slow value."""
    return (
        previous_fast is not None
        and previous_slow is not None
        and previous_fast <= previous_slow
        and current_fast > current_slow
    )


def _is_interval_close(timestamp_ns: int, interval_hours: int) -> bool:
    """Return whether a bar closes on the requested UTC hour boundary."""
    interval_ns = interval_hours * 60 * 60 * 1_000_000_000
    return timestamp_ns % interval_ns == 0


class _EmaSmaPair:
    """Track Pine-compatible EMA and SMA values and report bullish crosses."""

    def __init__(self, ema_period: int, sma_period: int) -> None:
        self._alpha = 2.0 / (ema_period + 1.0)
        self._ema: float | None = None
        self._sma_values: deque[float] = deque(maxlen=sma_period)
        self._previous_ema: float | None = None
        self._previous_sma: float | None = None

    def update(self, close: float) -> bool:
        """Update both averages and return a same-series bullish crossover."""
        if self._ema is None:
            self._ema = close
        else:
            self._ema = self._alpha * close + (1.0 - self._alpha) * self._ema

        self._sma_values.append(close)
        if len(self._sma_values) < self._sma_values.maxlen:
            return False

        current_sma = sum(self._sma_values) / len(self._sma_values)
        crossed = _crossed_above(
            self._previous_ema,
            self._previous_sma,
            self._ema,
            current_sma,
        )
        self._previous_ema = self._ema
        self._previous_sma = current_sma
        return crossed


class EmaSmaCrossoverTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 5
    sma_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.028


class EmaSmaCrossoverTrend(Strategy):
    """Long-only dual-timeframe crossover migrated from FMZ strategy 439079.

    A long entry requires the one-hour EMA/SMA crossover and the four-hour
    EMA/SMA crossover on the same one-hour bar. The Pine source attempts to
    close entry ``Buy`` by passing ``Exit`` to ``strategy.close``. Because
    Pine treats that argument as an entry ID, the call does not close the
    position. This implementation therefore preserves the effective lifecycle
    by holding the first long position instead of adding a signal exit.

    Managed runtime contract: the long entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1.0 ETH maps to ``order_fraction``). Added risk exit:
    ``stop_loss_pct`` below the actual average fill on completed bars; a hit,
    or a long without a strategy position record (e.g. after a restart),
    cancels orders and latches reduce-only closes until flat. After the stop
    the next simultaneous crossover may open a new long.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop and exit latch.
    """

    def __init__(self, config: EmaSmaCrossoverTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        if config.ema_period >= config.sma_period:
            raise ValueError("ema_period must be less than sma_period")

        self.instrument: Instrument | None = None
        self.base_bar_type = config.bar_type
        self._base_pair = _EmaSmaPair(config.ema_period, config.sma_period)
        self._four_hour_pair = _EmaSmaPair(config.ema_period, config.sma_period)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        self.request_bars(
            self.base_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.base_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.base_bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.base_bar_type or self.instrument is None:
            return

        base_cross, four_hour_cross = self._update_signals(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if (
            is_long
            and not self._exit_pending
            and self._stop_hit(long=True, high=bar.high.as_double(), low=bar.low.as_double())
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch()
            return
        if not (base_cross and four_hour_cross):
            return
        if is_long:
            return
        if self._has_pending_orders():
            return

        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return

        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        """Return ``(base_cross, four_hour_cross)`` for the current base bar."""
        close = bar.close.as_double()
        base_cross = self._base_pair.update(close)
        four_hour_cross = False
        if _is_interval_close(bar.ts_event, 4):
            four_hour_cross = self._four_hour_pair.update(close)
        return base_cross, four_hour_cross

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.base_bar_type)

    def on_reset(self) -> None:
        self._base_pair = _EmaSmaPair(
            self.config.ema_period,
            self.config.sma_period,
        )
        self._four_hour_pair = _EmaSmaPair(
            self.config.ema_period,
            self.config.sma_period,
        )
        self._exit_pending = False

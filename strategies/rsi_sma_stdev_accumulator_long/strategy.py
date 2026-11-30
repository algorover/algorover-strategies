from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-sma-stdev-accumulator-long"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


class _WilderRsi:
    """RSI on Pine's 0-100 scale."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._prev_close: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        change = close - self._prev_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count < self.period:
            self._avg_gain += gain
            self._avg_loss += loss
            if self._count == self.period:
                self._avg_gain /= self.period
                self._avg_loss /= self.period
                self._set_value()
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            self._set_value()
        self._prev_close = close

    def _set_value(self) -> None:
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._prev_close = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value = None


def _pop_stdev(values: list[float]) -> float:
    count = len(values)
    mean = sum(values) / count
    return sqrt(sum((value - mean) ** 2 for value in values) / count)


class RsiSmaStdevAccumulatorLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 7
    band_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiSmaStdevAccumulatorLong(Strategy):
    """RSI vs SMA±stdev band long entry with full exit.

    FMZ index 4730 (智能累加买入策略Intelligent-Accumulator-Buy-Strategy.md).
    Pine: ``rsi < rsima - bbstd`` long; ``rsi > rsima + bbstd`` closes long.
    Pyramiding, partial exits, and external-entry toggles omitted (honest
    bar substitute for accumulator bot). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. The former ``notional_fraction`` of
    account balance is a managed ``order_fraction`` of ``initial_capital x leverage``
    sized through the shared capital-fraction decision with the Runtime exposure
    snapshot (one position, no adds). Added ``stop_loss_pct`` loss exit from the actual
    average fill on completed bars; it (or a position without an average entry, e.g.
    after a restart) cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiSmaStdevAccumulatorLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        band = int(config.band_length)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_history: deque[float] = deque(maxlen=band)
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_sig, exit_sig = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if exit_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_sig and not is_long:
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._rsi.update(close)
        entry_sig = exit_sig = False
        if self._rsi.initialized and self._rsi.value is not None:
            self._rsi_history.append(self._rsi.value)
            band = int(self.config.band_length)
            if len(self._rsi_history) >= band and trade:
                window = list(self._rsi_history)[-band:]
                rsima = sum(window) / band
                bbstd = _pop_stdev(window)
                rsi = self._rsi.value
                entry_sig = rsi < rsima - bbstd
                exit_sig = rsi > rsima + bbstd
        return entry_sig, exit_sig

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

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

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_history.clear()
        self._exit_pending = False

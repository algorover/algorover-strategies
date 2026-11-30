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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma20-60-drawdown-stance"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
    if not config.drawdown_exit_pct < 100.0:
        raise ValueError("drawdown_exit_pct must be below 100")


class Sma2060DrawdownStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    monthly_ma_length: PositiveInt = 20
    quarterly_ma_length: PositiveInt = 60
    high_lookback: PositiveInt = 10
    drawdown_exit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class Sma2060DrawdownStance(Strategy):
    """Sticky SMA20/SMA60 long with drawdown and percent stop exits.

    FMZ index 3460 (Quant-Trading-Strategy-Based-on-Monthly-and-Quarterly-Moving-
    Average-Operation.md). Executable Pine uses daily ``sma(close,20)`` and
    ``sma(close,60)`` as monthly/quarterly proxies (not separate monthly bars).
    Long when ``sma20 > sma60`` and ``close > highest(10)*0.9``; close on death
    cross, 10% retreat from 10-day high, or 10% loss from avg entry. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``order_fraction`` replaces
    Pine ``default_qty_value=30``.
    Changelog 2026-08-14: drawdown/death-cross/stop exits run before pending gate.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction`` of
    ``initial_capital × leverage`` through the Runtime exposure snapshot) and a persistent
    exit latch (cancel open orders, keep closing reduce-only until flat with nothing
    pending). The source stop compares the close with the actual ``avg_px_open`` and is
    restart-safe.
    """

    def __init__(self, config: Sma2060DrawdownStanceConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma20 = SimpleMovingAverage(int(config.monthly_ma_length))
        self._sma60 = SimpleMovingAverage(int(config.quarterly_ma_length))
        self._highs: deque[float] = deque(maxlen=int(config.high_lookback))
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
        signals = self._advance(bar, trade=True)
        to_long, to_close, to_exit, to_stop = signals or (False, False, False, False)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if self._exit_pending or (is_long and (to_close or to_exit or to_stop)):
            # Every exit (including the source 10% stop) latches: cancel open orders and
            # keep closing reduce-only until actually flat with nothing pending.
            if self._latch_exit(is_long):
                return
            is_long = False

        if signals is None or self._has_pending():
            return

        if to_long and not is_long:
            self._enter_long(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._sma20.update_raw(close)
        self._sma60.update_raw(close)
        if not self._sma20.initialized or not self._sma60.initialized:
            return None
        if len(self._highs) < int(self.config.high_lookback):
            return None
        if not trade:
            return None

        sma20 = float(self._sma20.value)
        sma60 = float(self._sma60.value)
        highest10 = max(self._highs)
        dd_factor = 1.0 - float(self.config.drawdown_exit_pct) / 100.0
        to_long = sma20 > sma60 and close > highest10 * dd_factor
        to_close = sma20 < sma60
        to_exit = close < highest10 * dd_factor

        to_stop = False
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            avg = float(positions[0].avg_px_open)
            stop_factor = 1.0 - float(self.config.stop_loss_pct) / 100.0
            to_stop = close < avg * stop_factor

        return to_long, to_close, to_exit, to_stop

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on that path.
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._sma20.reset()
        self._sma60.reset()
        self._highs.clear()

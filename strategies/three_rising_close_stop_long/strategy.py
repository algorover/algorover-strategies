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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "three-rising-close-stop-long"


class ThreeRisingCloseStopLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 11.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class ThreeRisingCloseStopLong(Strategy):
    """Three consecutive rising closes long with percent stop.

    FMZ index 3651 (Continuous-Candle-Based-Dynamic-Grid-Adaptive-Moving-Average-with-Dynamic-Stop-Loss-Strategy.md).
    Executable Pine only compares four prior closes (no grid/MA despite title):
    long when ``close[3]>close[4]`` chain through ``close[1]>close[2]``; exit on the
    inverse chain or ``low <= stop`` where stop refreshes from ``close[1]`` on every
    ``longCondition`` bar while positioned. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): one long position sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot. A stop hit
    or inverse chain cancels open orders and closes reduce-only through a persistent
    exit latch until actually flat with nothing pending. After a restart a missing
    stop is rebuilt from the position's ``avg_px_open``; a long without a usable
    average price is latch-closed.

    Changelog:
    - 2026-08-17: Refresh stop from ``close[1]`` on each longCondition bar while long.
    - 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart stop rebuild.
    """

    def __init__(self, config: ThreeRisingCloseStopLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=6)
        self._stop_price = 0.0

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
        state = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            if self._exit_pending:
                return
            is_long = False  # latch cleared: flat with nothing pending
        if is_long and self._stop_price <= 0.0 and not self._restore_stop():
            self._latch_exit(True)
            return
        if state is None or self._has_pending():
            return
        long_signal, exit_signal, low = state
        close = bar.close.as_double()
        if is_long:
            if long_signal:
                entry_ref = list(self._closes)[-2]
                self._stop_price = entry_ref * (
                    1.0 - float(self.config.stop_loss_pct) / 100.0
                )
            if exit_signal or (self._stop_price > 0.0 and low <= self._stop_price):
                self._latch_exit(True)
        elif long_signal:
            entry_ref = list(self._closes)[-2]
            self._stop_price = entry_ref * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._enter(OrderSide.BUY, close)

    def _restore_stop(self) -> bool:
        """Rebuild a stop lost on restart from the actual average fill price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return False
        self._stop_price = avg * (100.0 - float(self.config.stop_loss_pct)) / 100.0
        return True

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._stop_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        if len(self._closes) < 5:
            return None
        closes = list(self._closes)
        c1, c2, c3, c4 = closes[-2], closes[-3], closes[-4], closes[-5]
        long_signal = c3 > c4 and c2 > c3 and c1 > c2
        exit_signal = c3 < c4 and c2 < c3 and c1 < c2
        if not trade:
            return None
        return long_signal, exit_signal, bar.low.as_double()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._stop_price = 0.0
        self._exit_pending = False

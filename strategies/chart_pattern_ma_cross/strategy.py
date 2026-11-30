from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class ChartPatternMaCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 90


class ChartPatternMaCross(Strategy):
    """Multi-pattern MA crossover entries with per-slot closes.

    FMZ index 3208 (Trend-Tracking-Strategy-Based-on-Moving-Average-Crossover.md).
    Executable Pine maps chart-pattern labels to SMA crosses: 50/200 long/close,
    10/30 and 20/50 additional longs, 10/20 short with 30/60 close. NETTING
    tracks slot flags; ``close("İHS_Long")`` / ``close("Pennant_Short")`` only
    flat when that slot opened the position. Review 2026-08-13: hs must flat
    when ``_ihs_active`` even if flag/triangle slots remain (pyramiding=0).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: ChartPatternMaCrossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma10 = SimpleMovingAverage(10)
        self._ma20 = SimpleMovingAverage(20)
        self._ma30 = SimpleMovingAverage(30)
        self._ma50 = SimpleMovingAverage(50)
        self._ma60 = SimpleMovingAverage(60)
        self._ma200 = SimpleMovingAverage(200)
        self._prev: dict[str, float | None] = {
            "ma10": None,
            "ma20": None,
            "ma30": None,
            "ma50": None,
            "ma60": None,
            "ma200": None,
        }
        self._ihs_active = False
        self._flag_active = False
        self._triangle_active = False
        self._pennant_active = False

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double())
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        ihs, hs, flag, triangle, pennant, inverse_triangle = signals

        if ihs:
            self._ihs_active = True
            self._ensure_long(close)
        if flag:
            self._flag_active = True
            self._ensure_long(close)
        if triangle:
            self._triangle_active = True
            self._ensure_long(close)
        if hs:
            if self._ihs_active:
                self._flat_long()
            self._ihs_active = False
        if pennant:
            self._pennant_active = True
            self._ensure_short(close)
        if inverse_triangle:
            was_pennant = self._pennant_active
            self._pennant_active = False
            if was_pennant:
                self._flat_short()

    def _ensure_long(self, close: float) -> None:
        if self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if not self.portfolio.is_net_long(self.config.instrument_id):
            self._enter(OrderSide.BUY, close)

    def _ensure_short(self, close: float) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if not self.portfolio.is_net_short(self.config.instrument_id):
            self._enter(OrderSide.SELL, close)

    def _flat_long(self) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _flat_short(self) -> None:
        if self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, close: float) -> tuple[bool, bool, bool, bool, bool, bool] | None:
        for ma in (self._ma10, self._ma20, self._ma30, self._ma50, self._ma60, self._ma200):
            ma.update_raw(close)
        if not all(
            ma.initialized
            for ma in (self._ma10, self._ma20, self._ma30, self._ma50, self._ma60, self._ma200)
        ):
            self._snapshot_current()
            return None

        ma10 = float(self._ma10.value)
        ma20 = float(self._ma20.value)
        ma30 = float(self._ma30.value)
        ma50 = float(self._ma50.value)
        ma60 = float(self._ma60.value)
        ma200 = float(self._ma200.value)

        prev10 = self._prev["ma10"]
        prev20 = self._prev["ma20"]
        prev30 = self._prev["ma30"]
        prev50 = self._prev["ma50"]
        prev60 = self._prev["ma60"]
        prev200 = self._prev["ma200"]

        ihs = hs = flag = triangle = pennant = inverse_triangle = False
        if None not in (prev50, prev200):
            ihs = prev50 <= prev200 and ma50 > ma200
            hs = prev50 >= prev200 and ma50 < ma200
        if None not in (prev10, prev30):
            flag = prev10 <= prev30 and ma10 > ma30
        if None not in (prev20, prev50):
            triangle = prev20 <= prev50 and ma20 > ma50
        if None not in (prev10, prev20):
            pennant = prev10 >= prev20 and ma10 < ma20
        if None not in (prev30, prev60):
            inverse_triangle = prev30 >= prev60 and ma30 < ma60

        self._prev["ma10"] = ma10
        self._prev["ma20"] = ma20
        self._prev["ma30"] = ma30
        self._prev["ma50"] = ma50
        self._prev["ma60"] = ma60
        self._prev["ma200"] = ma200
        return ihs, hs, flag, triangle, pennant, inverse_triangle

    def _snapshot_current(self) -> None:
        if self._ma10.initialized:
            self._prev["ma10"] = float(self._ma10.value)
        if self._ma20.initialized:
            self._prev["ma20"] = float(self._ma20.value)
        if self._ma30.initialized:
            self._prev["ma30"] = float(self._ma30.value)
        if self._ma50.initialized:
            self._prev["ma50"] = float(self._ma50.value)
        if self._ma60.initialized:
            self._prev["ma60"] = float(self._ma60.value)
        if self._ma200.initialized:
            self._prev["ma200"] = float(self._ma200.value)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_slug="chart-pattern-ma-cross", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chart-pattern-ma-cross", instrument_id=str(self.config.instrument_id),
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
        for ma in (self._ma10, self._ma20, self._ma30, self._ma50, self._ma60, self._ma200):
            ma.reset()
        for key in self._prev:
            self._prev[key] = None
        self._ihs_active = False
        self._flag_active = False
        self._triangle_active = False
        self._pennant_active = False

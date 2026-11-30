from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineWma:
    def __init__(self, period: int) -> None:
        self.period = max(1, period)
        self._values: deque[float] = deque(maxlen=self.period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        self.value = sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class _PineHma:
    def __init__(self, length: int) -> None:
        half = max(1, length // 2)
        sqrt_len = max(1, round(math.sqrt(length)))
        self._wma_half = _PineWma(half)
        self._wma_full = _PineWma(length)
        self._wma_outer = _PineWma(sqrt_len)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        wh = self._wma_half.update(src)
        wf = self._wma_full.update(src)
        if wh is None or wf is None:
            return None
        self.value = self._wma_outer.update(2.0 * wh - wf)
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class _SelectableMa:
    SUPPORTED = {"SMA", "EMA", "TEMA", "WMA", "HMA"}

    def __init__(self, kind: str, length: int) -> None:
        if kind not in self.SUPPORTED:
            raise ValueError(f"Unsupported MA type: {kind}")
        self.kind = kind
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._ema3: float | None = None
        self._wma = _PineWma(length)
        self._hma = _PineHma(length)
        self.value: float | None = None

    @staticmethod
    def _ema(prev: float | None, value: float, length: int) -> float:
        return value if prev is None else prev + (2.0 / (length + 1.0)) * (value - prev)

    def update(self, close: float) -> float | None:
        if self.kind == "SMA":
            self._values.append(close)
            if len(self._values) < self.length:
                return None
            self.value = sum(self._values) / self.length
        elif self.kind == "WMA":
            self.value = self._wma.update(close)
        elif self.kind == "HMA":
            self.value = self._hma.update(close)
        else:
            self._ema1 = self._ema(self._ema1, close, self.length)
            self._ema2 = self._ema(self._ema2, self._ema1, self.length)
            self._ema3 = self._ema(self._ema3, self._ema2, self.length)
            if self.kind == "EMA":
                self.value = self._ema1
            else:
                self.value = 3.0 * (self._ema1 - self._ema2) + self._ema3
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


STRATEGY_SLUG = "dynamic-ma-close-stance-long"


def _stop_hit(avg_entry_price: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long stop from the actual average fill; an unknown entry price fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)


class DynamicMaCloseStanceLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "SMA"
    ma_period: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DynamicMaCloseStanceLong(Strategy):
    """Selectable MA close-above long with close-below flat.

    FMZ index 3765 (Multi-Period-Dynamic-Moving-Average-Strategy.md).
    Executable Pine v3: ``buy = close > ma``, ``sell = close < ma``;
    ``strategy.entry`` when buy, ``strategy.close`` when sell (long-only).
    Default MA is SMA(7). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Backtest date window filter omitted (24/7 crypto).

    Managed runtime: one long position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot (replaces Pine
    ``floor(strategy.equity/close)`` sizing). A ``stop_loss_pct`` stop from the
    actual average fill latches a reduce-only exit until flat with no orders.
    """

    def __init__(self, config: DynamicMaCloseStanceLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = _SelectableMa(config.ma_type, int(config.ma_period))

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
        buy, sell = self._advance(bar, trade=True)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._latch_risk_exit()
            return
        if self._has_pending() or (not buy and not sell):
            return
        close = bar.close.as_double()
        if sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy and not is_long:
            self._enter(close)

    def _latch_risk_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._ma.update(close)
        if not self._ma.initialized or self._ma.value is None:
            return False, False
        ma_val = self._ma.value
        buy = close > ma_val
        sell = close < ma_val
        if not trade:
            buy = sell = False
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ma = _SelectableMa(self.config.ma_type, int(self.config.ma_period))

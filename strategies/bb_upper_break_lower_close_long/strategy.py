from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot

_MA_TYPES = ("SMA", "EMA", "SMMA (RMA)", "WMA", "VWMA")


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._pending: list[float] = []
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * src + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class _PineRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._pending: list[float] = []
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class BbUpperBreakLowerCloseLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ma_type: str = "SMA"
    warmup_days: PositiveInt = 90


class BbUpperBreakLowerCloseLong(Strategy):
    """Sticky Bollinger upper-band long with lower-band close; selectable basis MA.

    FMZ index 4488 (布林带突破动量跟踪交易策略-Bollinger-Bands-Breakout-Momentum-Trading-Strategy.md).
    Pine: ``strategy.entry("Long")`` when ``close > upper``; ``strategy.close("Long")``
    when ``close < lower``. Basis MA type defaults to SMA (options EMA / SMMA RMA /
    WMA / VWMA); band width is ``mult * ta.stdev(close, length)`` regardless of MA.
    Plot ``offset`` is display-only. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces Pine ``qty=1``.
    """

    def __init__(self, config: BbUpperBreakLowerCloseLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.ma_type not in _MA_TYPES:
            raise ValueError(f"ma_type must be one of {_MA_TYPES}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._ema = _PineEma(length)
        self._rma = _PineRma(length)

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
        bands = self._advance(bar, trade=True)
        if bands is None:
            return

        _basis, upper, lower = bands
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if close > upper and not is_long:
            if not self._has_pending():
                self._enter(close)
                is_long = True

        if is_long and close < lower:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _basis(self) -> float | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        kind = self.config.ma_type
        if kind == "SMA":
            return sum(window) / length
        if kind == "EMA":
            return self._ema.value
        if kind == "SMMA (RMA)":
            return self._rma.value
        if kind == "WMA":
            weights = range(1, length + 1)
            return sum(v * w for v, w in zip(window, weights)) / sum(weights)
        vols = list(self._volumes)
        denom = sum(vols)
        if denom <= 0.0:
            return sum(window) / length
        return sum(p * v for p, v in zip(window, vols)) / denom

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._volumes.append(bar.volume.as_double())
        self._ema.update(close)
        self._rma.update(close)
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        basis = self._basis()
        if basis is None:
            return None
        window = list(self._closes)
        mean = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - mean) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        if not trade:
            return None
        return basis, upper, lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-upper-break-lower-close-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-break-lower-close-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._ema.reset()
        self._rma.reset()

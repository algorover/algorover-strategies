from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-type-cross-flip"


def _source_price(bar: Bar, name: str) -> float:
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "close": close,
        "high": high,
        "low": low,
        "open": open_price,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class _PineMovingAverage:
    """Pine ``getPoint`` MA variants used by FMZ 3140."""

    SUPPORTED = {"SMA", "EMA", "WMA", "HMA", "VWMA", "RMA", "TEMA"}

    def __init__(self, kind: str, length: int) -> None:
        if kind not in self.SUPPORTED:
            raise ValueError(f"Unsupported MA type: {kind}")
        self.kind = kind
        self.length = length
        self.values: deque[float] = deque(maxlen=max(length * 3, length + 4))
        self.volumes: deque[float] = deque(maxlen=length)
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._ema3: float | None = None
        self._rma: float | None = None
        self._hull_raw: deque[float] = deque(maxlen=max(length * 2, length + 4))
        self.value = 0.0
        self.initialized = False

    @staticmethod
    def _ema(prev: float | None, value: float, length: int) -> float:
        return value if prev is None else prev + (2.0 / (length + 1.0)) * (value - prev)

    @staticmethod
    def _wma(values: list[float], length: int) -> float:
        window = values[-length:]
        weights = range(1, len(window) + 1)
        return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)

    def update(self, value: float, volume: float) -> None:
        self.values.append(value)
        self.volumes.append(volume)
        values = list(self.values)
        n = min(len(values), self.length)

        if self.kind == "SMA":
            self.value = sum(values[-n:]) / n
        elif self.kind == "WMA":
            self.value = self._wma(values, n)
        elif self.kind == "VWMA":
            prices = values[-n:]
            vols = list(self.volumes)[-len(prices) :]
            denom = sum(vols)
            self.value = sum(p * v for p, v in zip(prices, vols, strict=True)) / denom if denom else prices[-1]
        elif self.kind == "RMA":
            if self._rma is None:
                self._rma = value
            else:
                self._rma = (self._rma * (self.length - 1) + value) / self.length
            self.value = self._rma
        elif self.kind == "HMA":
            half = max(1, self.length // 2)
            sqrt_len = max(1, round(math.sqrt(self.length)))
            wma_half = self._wma(values, min(len(values), half))
            wma_full = self._wma(values, n)
            hull_raw = 2.0 * wma_half - wma_full
            self._hull_raw.append(hull_raw)
            hull_values = list(self._hull_raw)
            self.value = self._wma(hull_values, min(len(hull_values), sqrt_len))
        else:
            self._ema1 = self._ema(self._ema1, value, self.length)
            self._ema2 = self._ema(self._ema2, self._ema1, self.length)
            self._ema3 = self._ema(self._ema3, self._ema2, self.length)
            if self.kind == "EMA":
                self.value = self._ema1
            else:
                self.value = 3.0 * (self._ema1 - self._ema2) + self._ema3
        self.initialized = len(self.values) >= self.length

    def reset(self) -> None:
        self.__init__(self.kind, self.length)


class DualMaTypeCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type_1: str = "SMA"
    length_1: PositiveInt = 10
    source_1: str = "close"
    ma_type_2: str = "SMA"
    length_2: PositiveInt = 50
    source_2: str = "close"
    short_only: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMaTypeCrossFlip(Strategy):
    """Configurable dual-MA crossover flip with optional short-only mode.

    FMZ index 3140 (基于双均线交叉交易策略-A-Double-Moving-Average-Crossover-Trading-Strategy.md).
    Pine ``crossover(p1,p2)`` opens long (or closes short when ``shortOnly``); ``crossunder`` opens
    short. MA types: SMA/EMA/WMA/HMA/VWMA/RMA/TEMA. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-13: HMA outer WMA uses rolling hull-raw series; RMA seeds with first
    source value like Pine ``rma()``.
    """

    def __init__(self, config: DualMaTypeCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.length_1 >= config.length_2:
            raise ValueError("length_1 must be less than length_2")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _PineMovingAverage(config.ma_type_1, int(config.length_1))
        self._slow = _PineMovingAverage(config.ma_type_2, int(config.length_2))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if short_sig and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)
        elif long_sig:
            if self.config.short_only:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                if is_short:
                    self._defer_flip(OrderSide.BUY, close)
                    return
                self._enter(OrderSide.BUY, close)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        vol = bar.volume.as_double()
        self._fast.update(_source_price(bar, self.config.source_1), vol)
        self._slow.update(_source_price(bar, self.config.source_2), vol)
        long_sig = short_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            prev_fast = self._prev_fast
            prev_slow = self._prev_slow
            fast_val = self._fast.value
            slow_val = self._slow.value
            if prev_fast is not None and prev_slow is not None:
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                short_sig = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        elif self._fast.initialized and self._slow.initialized:
            self._prev_fast = self._fast.value
            self._prev_slow = self._slow.value
        return long_sig, short_sig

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False
        self._deferred_entry = None

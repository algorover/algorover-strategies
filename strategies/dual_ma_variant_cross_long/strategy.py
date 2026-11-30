from __future__ import annotations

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


STRATEGY_SLUG = "dual-ma-variant-cross-long"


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
        "typical": (high + low + close) / 3.0,
        "center": (high + low) / 2.0,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
    }
    try:
        return sources[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class _PineMovingAverage:
    SUPPORTED = {"SMA", "EMA", "DEMA", "TEMA", "WMA", "VWMA"}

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
        else:
            self._ema1 = self._ema(self._ema1, value, self.length)
            self._ema2 = self._ema(self._ema2, self._ema1, self.length)
            self._ema3 = self._ema(self._ema3, self._ema2, self.length)
            if self.kind == "EMA":
                self.value = self._ema1
            elif self.kind == "DEMA":
                self.value = 2.0 * self._ema1 - self._ema2
            else:
                self.value = 3.0 * (self._ema1 - self._ema2) + self._ema3
        self.initialized = len(self.values) >= self.length

    def reset(self) -> None:
        self.__init__(self.kind, self.length)


class DualMaVariantCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "EMA"
    short_length: PositiveInt = 1
    long_length: PositiveInt = 20
    price_source: str = "typical"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class DualMaVariantCrossLong(Strategy):
    """Configurable dual-MA golden-cross long with death-cross flat.

    FMZ index 3174 (基于双移动平均线交叉策略-Dual-Moving-Average-Crossover-Strategy.md).
    Pine ``ta.crossover(shortMA, longMA)`` opens long; ``ta.crossunder`` calls
    ``strategy.close`` (no short). MA types: SMA/EMA/DEMA/TEMA/WMA/VWMA on Typical
    price by default. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces Pine fixed sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMaVariantCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _PineMovingAverage(config.ma_type, int(config.short_length))
        self._slow = _PineMovingAverage(config.ma_type, int(config.long_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
        long_sig, exit_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending() or (not long_sig and not exit_sig):
            return

        close = bar.close.as_double()
        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif long_sig and not in_position:
            self._enter(close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Unexpected short or a net position without a strategy record: exit rather
            # than hold it unprotected (the strategy is long-only).
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        src = _source_price(bar, self.config.price_source)
        vol = bar.volume.as_double()
        self._fast.update(src, vol)
        self._slow.update(src, vol)
        long_sig = exit_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            prev_fast = self._prev_fast
            prev_slow = self._prev_slow
            fast_val = self._fast.value
            slow_val = self._slow.value
            if prev_fast is not None and prev_slow is not None:
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                exit_sig = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        elif self._fast.initialized and self._slow.initialized:
            self._prev_fast = self._fast.value
            self._prev_slow = self._slow.value
        return long_sig, exit_sig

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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False

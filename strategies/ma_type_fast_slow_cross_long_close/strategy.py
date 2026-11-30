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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Vwma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prices: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.initialized = False

    def update(self, price: float, volume: float) -> None:
        self._prices.append(price)
        self._volumes.append(volume)
        prices = list(self._prices)
        vols = list(self._volumes)
        denom = sum(vols)
        self.value = sum(p * v for p, v in zip(prices, vols, strict=True)) / denom if denom else price
        self.initialized = len(prices) >= self.length

    def reset(self) -> None:
        self._prices.clear()
        self._volumes.clear()
        self.value = 0.0
        self.initialized = False


STRATEGY_SLUG = "ma-type-fast-slow-cross-long-close"


class MaTypeFastSlowCrossLongCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    ma_type: str = "SMA"
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaTypeFastSlowCrossLongClose(Strategy):
    """Configurable fast/slow MA crossover long with opposite-cross close.

    FMZ index 3851 (Adaptive-Moving-Average-Crossover-Quantitative-Strategy-Trend-Following-and-Trading-Signal-Optimization.md).
    Executable Pine: ``ta.crossover(fastMA, slowMA)`` opens long; ``ta.crossunder`` closes.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot
    (the legacy ``notional_fraction`` 0.30 that replaced percent sizing maps to
    ``order_fraction`` 0.30 at venue leverage 1).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage below the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending,
    with no entry on that path. A position without a strategy position record (for
    example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: MaTypeFastSlowCrossLongCloseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        ma_type = config.ma_type.upper()
        if ma_type not in {"SMA", "EMA", "WMA", "VWMA"}:
            raise ValueError(f"Unsupported ma_type: {config.ma_type}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_type = ma_type
        if ma_type == "SMA":
            self._fast = SimpleMovingAverage(int(config.fast_length))
            self._slow = SimpleMovingAverage(int(config.slow_length))
            self._vwma_fast = self._vwma_slow = None
        elif ma_type == "EMA":
            self._fast = ExponentialMovingAverage(int(config.fast_length))
            self._slow = ExponentialMovingAverage(int(config.slow_length))
            self._vwma_fast = self._vwma_slow = None
        elif ma_type == "WMA":
            self._fast = WeightedMovingAverage(int(config.fast_length))
            self._slow = WeightedMovingAverage(int(config.slow_length))
            self._vwma_fast = self._vwma_slow = None
        else:
            self._fast = self._slow = None
            self._vwma_fast = _Vwma(int(config.fast_length))
            self._vwma_slow = _Vwma(int(config.slow_length))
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
        enter_long, close_long = self._advance(bar, trade=True)
        self._trade(bar, enter_long, close_long)

    def _trade(self, bar: Bar, entry_signal: bool, exit_signal: bool) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            return
        if in_position:
            if is_long and exit_signal:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_signal:
            self._enter(bar.close.as_double())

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
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Missing strategy position record or an unexpected short: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        del trade
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        if self._ma_type == "VWMA":
            assert self._vwma_fast is not None and self._vwma_slow is not None
            self._vwma_fast.update(close, volume)
            self._vwma_slow.update(close, volume)
            fast_val = self._vwma_fast.value
            slow_val = self._vwma_slow.value
            ready = self._vwma_fast.initialized and self._vwma_slow.initialized
        else:
            assert self._fast is not None and self._slow is not None
            self._fast.update_raw(close)
            self._slow.update_raw(close)
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            ready = self._fast.initialized and self._slow.initialized
        enter_long = close_long = False
        if ready and prev_fast is not None and prev_slow is not None:
            enter_long = prev_fast <= prev_slow and fast_val > slow_val
            close_long = prev_fast >= prev_slow and fast_val < slow_val
        if ready:
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return enter_long, close_long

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        if self._ma_type == "VWMA":
            if self._vwma_fast is not None:
                self._vwma_fast.reset()
            if self._vwma_slow is not None:
                self._vwma_slow.reset()
        elif self._fast is not None:
            self._fast.reset()
        if self._slow is not None and self._ma_type != "VWMA":
            self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False

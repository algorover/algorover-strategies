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

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-hma-cross-flip"


def _wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def _pine_hma(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(values) < length:
        return None
    raw_series: list[float] = []
    items = list(values)
    for end in range(length, len(items) + 1):
        segment = items[end - length : end]
        seg_deque: deque[float] = deque(segment, maxlen=length)
        wma_half = _wma_last(seg_deque, half)
        wma_full = _wma_last(seg_deque, length)
        if wma_half is None or wma_full is None:
            continue
        raw_series.append(2.0 * wma_half - wma_full)
    if len(raw_series) < sqrt_len:
        return None
    tail = deque(raw_series[-sqrt_len:], maxlen=sqrt_len)
    return _wma_last(tail, sqrt_len)


class MtfHmaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    slow_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    fast_hma_length: PositiveInt = 17
    slow_hma_length: PositiveInt = 25
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfHmaCrossFlip(Strategy):
    """Multi-timeframe HMA crossover long/short flip.

    FMZ index 3758 (Multi-Timeframe-Hull-Moving-Average-Crossover-Strategy.md).
    Long on ``crossover(hullma_1, hullma_2)``; short on crossunder. Pine
    ``request.security`` feeds: 25m → ``30-MINUTE`` (Binance no 25m), 75m →
    ``1-HOUR`` (Binance no 75m); plot-only 125m HMA omitted. Chart
    ``period: 1h`` drives evaluation on ``1-HOUR-LAST-EXTERNAL``. TF-remap
    length rescale (2026-08-17): fast ``round(20*25/30)=17``, slow
    ``round(20*75/60)=25`` to preserve Pine 20-bar wall-clock windows.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    An opposite cross closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. The source has no loss exit, so ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) is checked on every completed signal bar
    (also after a restart); a position without a strategy position record is closed. Risk
    exits latch reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: MtfHmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.fast_bar_spec}",
        )
        self.slow_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.slow_bar_spec}",
        )
        fast_len = int(config.fast_hma_length)
        slow_len = int(config.slow_hma_length)
        self._fast_closes: deque[float] = deque(
            maxlen=max(fast_len * 3, fast_len + 8),
        )
        self._slow_closes: deque[float] = deque(
            maxlen=max(slow_len * 3, slow_len + 8),
        )
        self._fast_hma: float | None = None
        self._slow_hma: float | None = None
        self._prev_fast_hma: float | None = None
        self._prev_slow_hma: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.fast_bar_type, start=start)
        self.request_bars(self.slow_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.fast_bar_type)
        self.subscribe_bars(self.slow_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.fast_bar_type:
            self._update_fast(data.close.as_double())
        elif data.bar_type == self.slow_bar_type:
            self._update_slow(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.fast_bar_type:
            self._update_fast(bar.close.as_double())
            return
        if bar.bar_type == self.slow_bar_type:
            self._update_slow(bar.close.as_double())
        if bar.bar_type != self.signal_bar_type:
            return

        long_sig, short_sig = self._cross_signals()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _update_fast(self, close: float) -> None:
        self._fast_closes.append(close)
        hma = _pine_hma(self._fast_closes, int(self.config.fast_hma_length))
        if hma is not None:
            self._fast_hma = hma

    def _update_slow(self, close: float) -> None:
        self._slow_closes.append(close)
        hma = _pine_hma(self._slow_closes, int(self.config.slow_hma_length))
        if hma is not None:
            self._slow_hma = hma

    def _cross_signals(self) -> tuple[bool, bool]:
        long_sig = short_sig = False
        if (
            self._fast_hma is not None
            and self._slow_hma is not None
            and self._prev_fast_hma is not None
            and self._prev_slow_hma is not None
        ):
            long_sig = self._prev_fast_hma <= self._prev_slow_hma and self._fast_hma > self._slow_hma
            short_sig = self._prev_fast_hma >= self._prev_slow_hma and self._fast_hma < self._slow_hma
        if self._fast_hma is not None and self._slow_hma is not None:
            self._prev_fast_hma = self._fast_hma
            self._prev_slow_hma = self._slow_hma
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.unsubscribe_bars(self.fast_bar_type)
        self.unsubscribe_bars(self.slow_bar_type)

    def on_reset(self) -> None:
        self._fast_closes.clear()
        self._slow_closes.clear()
        self._fast_hma = None
        self._slow_hma = None
        self._prev_fast_hma = None
        self._prev_slow_hma = None
        self._exit_pending = False
        self._deferred_entry = None

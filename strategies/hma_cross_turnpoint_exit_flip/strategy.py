from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

MaType = Literal["SMA", "EMA", "HMA", "VWMA"]

STRATEGY_SLUG = "hma-cross-turnpoint-exit-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


def _vwma(source: deque[float], volumes: deque[float], length: int) -> float | None:
    if len(source) < length or len(volumes) < length:
        return None
    src_window = list(source)[-length:]
    vol_window = list(volumes)[-length:]
    vol_sum = sum(vol_window)
    if vol_sum == 0.0:
        return src_window[-1]
    return sum(v * w for v, w in zip(src_window, vol_window, strict=True)) / vol_sum


class HmaCrossTurnpointExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 5
    slow_ma_length: PositiveInt = 7
    fast_ma_type: MaType = "HMA"
    slow_ma_type: MaType = "HMA"
    roc_lookback: PositiveInt = 1
    slope_threshold_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class HmaCrossTurnpointExitFlip(Strategy):
    """Dual MA crossover entries with fast-MA ROC turning-point close exits.

    FMZ index 5531 (逆转双均线交叉策略Reversal-Dual-Moving-Average-Crossover-Strategy.md).
    Pine defaults HMA(5)/HMA(7); long on ``crossover(fast, slow)``, short on
    ``crossunder``; ROC turning points close open legs. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: review 5531 — same-bar turnpoint exit after entry
    matches Pine ``strategy.entry`` then ``strategy.close`` order.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite cross closes the open
    position reduce-only first and defers the new side until ``on_position_closed``
    proves the account flat with no pending orders. A cross whose own turning-point
    exit fires on the same bar (Pine entry then close, net flat) no longer opens.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a signal bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing
    pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HmaCrossTurnpointExitFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        slow = int(config.slow_ma_length)
        fast = int(config.fast_ma_length)
        maxlen = max(slow * 3, slow + 8)
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._volumes: deque[float] = deque(maxlen=maxlen)
        self._fast_ema = (
            ExponentialMovingAverage(fast) if config.fast_ma_type == "EMA" else None
        )
        self._slow_ema = (
            ExponentialMovingAverage(slow) if config.slow_ma_type == "EMA" else None
        )
        self._fast_sma = SimpleMovingAverage(fast) if config.fast_ma_type == "SMA" else None
        self._slow_sma = SimpleMovingAverage(slow) if config.slow_ma_type == "SMA" else None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._fast_history: deque[float] = deque(maxlen=int(config.roc_lookback) + 2)
        self._prev_roc: float | None = None
        self._ma_up = False
        self._ma_down = False
        self._prev_ma_up = False
        self._prev_ma_down = False
        self._slope_threshold = config.slope_threshold_pct / 100.0

    def _ma_value(
        self,
        close: float,
        volume: float,
        length: int,
        ma_type: MaType,
        ema: ExponentialMovingAverage | None,
        sma: SimpleMovingAverage | None,
    ) -> float | None:
        if ma_type == "EMA":
            assert ema is not None
            ema.update_raw(close)
            return float(ema.value) if ema.initialized else None
        if ma_type == "SMA":
            assert sma is not None
            sma.update_raw(close)
            return float(sma.value) if sma.initialized else None
        if ma_type == "VWMA":
            return _vwma(self._closes, self._volumes, length)
        return _pine_hma(self._closes, length)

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        side: OrderSide | None = None
        if signals["long_entry"] and not is_long:
            side = OrderSide.BUY
        elif signals["short_entry"] and not is_short:
            side = OrderSide.SELL
        if side is not None:
            # Pine enters then closes when the new side's turning-point exit fires on the
            # same bar; the net result is flat, so no opening is submitted in that case.
            same_bar_exit = signals["long_exit"] if side == OrderSide.BUY else signals["short_exit"]
            if in_position:
                # Close the opposite position first; open only once actually flat.
                if not same_bar_exit:
                    self._deferred_entry = (side, close)
                self.close_all_positions(trade_id, reduce_only=True)
                return
            if not same_bar_exit:
                self._enter(side, close)
            return
        if (signals["long_exit"] and is_long) or (signals["short_exit"] and is_short):
            self.close_all_positions(trade_id, reduce_only=True)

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._closes.append(close)
        self._volumes.append(volume)
        fast_val = self._ma_value(
            close,
            volume,
            int(self.config.fast_ma_length),
            self.config.fast_ma_type,
            self._fast_ema,
            self._fast_sma,
        )
        slow_val = self._ma_value(
            close,
            volume,
            int(self.config.slow_ma_length),
            self.config.slow_ma_type,
            self._slow_ema,
            self._slow_sma,
        )
        if fast_val is None or slow_val is None:
            return None
        lookback = int(self.config.roc_lookback)
        roc = None
        if len(self._fast_history) >= lookback:
            base = self._fast_history[-lookback]
            if base != 0.0:
                roc = 100.0 * (fast_val - base) / base
        self._fast_history.append(fast_val)
        self._prev_ma_up = self._ma_up
        self._prev_ma_down = self._ma_down
        if roc is not None and self._prev_roc is not None:
            if _crossed_over(self._prev_roc, self._slope_threshold, roc, self._slope_threshold):
                self._ma_up = True
                self._ma_down = False
            if _crossed_under(self._prev_roc, -self._slope_threshold, roc, -self._slope_threshold):
                self._ma_up = False
                self._ma_down = True
        self._prev_roc = roc
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade or prev_fast is None or prev_slow is None:
            return None
        return {
            "long_entry": _crossed_over(prev_fast, prev_slow, fast_val, slow_val),
            "short_entry": _crossed_under(prev_fast, prev_slow, fast_val, slow_val),
            "long_exit": self._ma_down and self._prev_ma_up,
            "short_exit": self._ma_up and self._prev_ma_down,
        }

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
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        if self._fast_ema is not None:
            self._fast_ema.reset()
        if self._slow_ema is not None:
            self._slow_ema.reset()
        if self._fast_sma is not None:
            self._fast_sma.reset()
        if self._slow_sma is not None:
            self._slow_sma.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._fast_history.clear()
        self._prev_roc = None
        self._ma_up = False
        self._ma_down = False
        self._prev_ma_up = False
        self._prev_ma_down = False
        self._exit_pending = False
        self._deferred_entry = None

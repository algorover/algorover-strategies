from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "knn-rsi-ma-trend"

BUY = 1
SELL = -1
CLEAR = 0


class KnnRsiMaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_window: PositiveInt = 8
    long_window: PositiveInt = 29
    base_k: PositiveInt = 400
    bar_threshold: PositiveInt = 300
    ma_length: PositiveInt = 40
    use_ma_filter: bool = True
    atr_period: PositiveInt = 7
    atr_stop_multiplier: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KnnRsiMaTrend(Strategy):
    """Hand-rolled Pine kNN RSI trend follower with SMA filter and ATR stop.

    FMZ index 2958 — 基于kNN的趋势跟随策略kNN-based-Trend-Following-Strategy.md.
    Default features are RSI(long_window) and RSI(short_window). Training label is
    ``sign(close[1]-close[0])``. Neighbour pick follows Pine's max-distance loop
    with persistent ``predictions`` array and ``k = floor(sqrt(base_k))``. Entries
    on signal transitions with optional SMA(ma_length) filter; reverse signals close
    first and open once flat. ATR stop refreshed on position changes. Date-range filter omitted
    (always in window). No new ML dependencies.

    Changelog:
    - 2026-08-12: Fix label sign to match ``sign(close[1]-close[0])``; keep
      predictions deque across bars like Pine ``var`` array; same-bar flip on
      reverse startLong/startShort.
    - 2026-09-26: Strategy Refactor V3. Openings go only through the shared managed
      capital-fraction decision with the Runtime exposure snapshot (replacing the
      account-balance ``notional_fraction``). A reverse signal closes reduce-only first
      and opens the new side only in ``on_position_closed`` once flat with nothing
      pending. The ATR stop stays anchored at entry; after a restart it is rebuilt from
      the actual average entry with the current ATR, and a net position without a
      strategy position record is closed. Stop exits latch until flat with nothing
      pending. The kNN is computed on-line from the bar stream (no model file).
    """

    def __init__(self, config: KnnRsiMaTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_multiplier < 0.1:
            raise ValueError("atr_stop_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._k = int(math.floor(math.sqrt(int(config.base_k))))
        self._rsi_long = RelativeStrengthIndex(int(config.long_window), ma_type=MovingAverageType.WILDER)
        self._rsi_short = RelativeStrengthIndex(int(config.short_window), ma_type=MovingAverageType.WILDER)
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self.atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._feature1: list[float] = []
        self._feature2: list[float] = []
        self._directions: list[int] = []
        self._predictions: deque[int] = deque()
        self._prev_close: float | None = None
        self._signal = CLEAR
        self._prev_signal = CLEAR
        self._bars_in_signal = 0
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        self._prev_signal = self._signal
        ctx = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if ctx is None:
            return
        prediction, close, atr_val = ctx
        in_position = self.portfolio.is_net_long(self.config.instrument_id) or (
            self.portfolio.is_net_short(self.config.instrument_id)
        )
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        elif in_position and not self._ensure_stop(atr_val):
            self._latch_exit(True)
            return
        if self._has_pending():
            return
        long_pred = prediction > 0.0
        short_pred = prediction < 0.0
        if self._bars_in_signal >= int(self.config.bar_threshold):
            self._signal = CLEAR
            self._bars_in_signal = 0
        else:
            self._bars_in_signal += 1
        if long_pred:
            self._signal = BUY
        elif short_pred:
            self._signal = SELL
        else:
            self._signal = CLEAR
        changed = self._signal != self._prev_signal
        start_long = changed and self._signal == BUY
        start_short = changed and self._signal == SELL
        bullish_ma = close > self._ma.value if self.config.use_ma_filter else True
        bearish_ma = close < self._ma.value if self.config.use_ma_filter else True
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        long_ok = self.config.allow_long and start_long and bullish_ma and not start_short
        short_ok = self.config.allow_short and start_short and bearish_ma and not start_long
        if is_long:
            if self._stop_price > 0.0 and close <= self._stop_price:
                self._latch_exit(True)
                return
            if start_short:
                self._stop_price = 0.0
                if short_ok:
                    self._flip(OrderSide.SELL, close, atr_val)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short:
            if self._stop_price > 0.0 and close >= self._stop_price:
                self._latch_exit(True)
                return
            if start_long:
                self._stop_price = 0.0
                if long_ok:
                    self._flip(OrderSide.BUY, close, atr_val)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self.config.allow_long and start_long and bullish_ma and not start_short and not is_long:
            self._enter(OrderSide.BUY, close, atr_val)
        elif self.config.allow_short and start_short and bearish_ma and not start_long and not is_short:
            self._enter(OrderSide.SELL, close, atr_val)

    def _advance(self, bar: Bar, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        high, low = bar.high.as_double(), bar.low.as_double()
        self._rsi_long.update_raw(close)
        self._rsi_short.update_raw(close)
        self._ma.update_raw(close)
        self.atr.update_raw(high, low, close)
        if (
            not self._rsi_long.initialized
            or not self._rsi_short.initialized
            or not self._ma.initialized
            or not self.atr.initialized
        ):
            self._prev_close = close
            return None
        f1 = self._rsi_long.value
        f2 = self._rsi_short.value
        if self._prev_close is not None:
            # Pine: int(math.sign(close[1] - close[0])) with BUY=+1, SELL=-1.
            delta = self._prev_close - close
            if delta > 0.0:
                label = BUY
            elif delta < 0.0:
                label = SELL
            else:
                label = CLEAR
            self._feature1.append(f1)
            self._feature2.append(f2)
            self._directions.append(label)
        self._prev_close = close
        prediction = self._predict(f1, f2)
        if not trade:
            return None
        return prediction, close, self.atr.value

    def _predict(self, f1: float, f2: float) -> float:
        size = len(self._directions)
        if size == 0:
            return 0.0
        # Pine keeps ``var predictions`` across bars; only shift when pushing at cap k.
        maxdist = -999.0
        for i in range(size):
            d = math.sqrt((f1 - self._feature1[i]) ** 2 + (f2 - self._feature2[i]) ** 2)
            if d > maxdist:
                maxdist = d
                if len(self._predictions) >= self._k:
                    self._predictions.popleft()
                self._predictions.append(self._directions[i])
        return float(sum(self._predictions))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _ensure_stop(self, atr_val: float) -> bool:
        """Rebuild a missing ATR stop from the actual average entry; False if impossible."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        distance = atr_val * float(self.config.atr_stop_multiplier)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        self._stop_price = entry - distance if is_long else entry + distance
        return self._stop_price > 0.0

    def _flip(self, side: OrderSide, price: float, atr_val: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, atr_val)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr_val)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._stop_price = 0.0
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

    def _enter(self, side: OrderSide, price: float, atr_val: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        mult = float(self.config.atr_stop_multiplier)
        if side == OrderSide.BUY:
            self._stop_price = price - atr_val * mult
        else:
            self._stop_price = price + atr_val * mult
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
        self._rsi_long.reset()
        self._rsi_short.reset()
        self._ma.reset()
        self.atr.reset()
        self._feature1.clear()
        self._feature2.clear()
        self._directions.clear()
        self._predictions.clear()
        self._prev_close = None
        self._signal = CLEAR
        self._prev_signal = CLEAR
        self._bars_in_signal = 0
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

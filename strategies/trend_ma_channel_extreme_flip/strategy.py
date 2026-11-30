from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-ma-channel-extreme-flip"


def bar_color(open_: float, close: float) -> int:
    if close > open_:
        return 1
    if close < open_:
        return -1
    return 0


def color_bars_match(bars_q: int, current: int, prev1: int, prev2: int, *, bullish: bool) -> bool:
    target = 1 if bullish else -1
    if bars_q == 0:
        return True
    if bars_q == 1:
        return current == target
    if bars_q == 2:
        return current == target and prev1 == target
    return current == target and prev1 == target and prev2 == target


class _FastRsi:
    def __init__(self) -> None:
        self._prev: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        change = close - self._prev
        self._prev = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= 2:
            self._avg_gain = ((self._count - 1) * self._avg_gain + gain) / self._count
            self._avg_loss = ((self._count - 1) * self._avg_loss + loss) / self._count
        else:
            self._avg_gain = (self._avg_gain + gain) / 2.0
            self._avg_loss = (self._avg_loss + loss) / 2.0
        if self._count < 2:
            return None
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain > 0.0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self._prev = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value = None


class TrendMaChannelExtremeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    use_fast_ma_filter: bool = True
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 21
    bars_q: PositiveInt = 2
    need_extreme: bool = True
    mac_length: PositiveInt = 10
    len_sma_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class TrendMaChannelExtremeFlip(Strategy):
    """Noro Trend MAs v2.3 dual-channel flip with crypto-bottom long leg.

    FMZ index 5381 (Trend-Moving-Average-Trading-Strategy.md). Slow/fast price-channel
    centers, recursive trend, candle-color filter, extreme long (up2), and crypto-bottom
    long (up3). Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    ``stop_loss_pct`` (not in the source) exits from the actual average fill with a latch.
    """

    def __init__(self, config: TrendMaChannelExtremeFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if int(config.bars_q) > 3:
            raise ValueError("bars_q must be <= 3")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        slow = int(config.slow_length)
        fast = int(config.fast_length)
        self._src_window: deque[float] = deque(maxlen=slow + 1)
        self._fast_window: deque[float] = deque(maxlen=fast + 1)
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._opens: deque[float] = deque(maxlen=3)
        self._closes: deque[float] = deque(maxlen=3)
        self._bar_colors: deque[int] = deque(maxlen=3)
        self._mac = SimpleMovingAverage(int(config.mac_length))
        self._len_sma = SimpleMovingAverage(int(config.len_sma_length))
        self._fast_rsi = _FastRsi()
        self._trend = 0
        self._prev_center: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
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
            is_long = is_short = False
        long_sig, short_sig = signals
        if self._has_pending():
            return
        close = bar.close.as_double()
        side = None
        closing = False
        if long_sig and self.config.allow_long:
            closing = is_short
            if not is_long:
                side = OrderSide.BUY
        elif short_sig and self.config.allow_short:
            closing = is_long
            if not is_short:
                side = OrderSide.SELL
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._src_window.append(close)
        self._fast_window.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_)
        self._closes.append(close)
        color = bar_color(open_, close)
        self._bar_colors.append(color)
        self._mac.update_raw(close)
        if self._mac.initialized:
            dev = abs(close - float(self._mac.value))
            self._len_sma.update_raw(dev)
        self._fast_rsi.update(close)

        slow_len = int(self.config.slow_length)
        fast_len = int(self.config.fast_length)
        if len(self._src_window) < slow_len or len(self._fast_window) < fast_len:
            return False, False

        slow_slice = list(self._src_window)[-slow_len:]
        fast_slice = list(self._fast_window)[-fast_len:]
        center = (max(slow_slice) + min(slow_slice)) / 2.0
        center2 = (max(fast_slice) + min(fast_slice)) / 2.0

        prev_center = self._prev_center
        prev_low = self._prev_low
        prev_high = self._prev_high
        if prev_center is not None and prev_low is not None and prev_high is not None:
            if low > center and prev_low > prev_center:
                self._trend = 1
            elif high < center and prev_high < prev_center:
                self._trend = -1

        self._prev_center = center
        self._prev_low = low
        self._prev_high = high

        bars_q = int(self.config.bars_q)
        current = self._bar_colors[-1]
        prev1 = self._bar_colors[-2] if len(self._bar_colors) >= 2 else 0
        prev2 = self._bar_colors[-3] if len(self._bar_colors) >= 3 else 0
        redbars = color_bars_match(bars_q, current, prev1, prev2, bullish=False)
        greenbars = color_bars_match(bars_q, current, prev1, prev2, bullish=True)

        fast_ok_long = low < center2 or not self.config.use_fast_ma_filter
        fast_ok_short = high > center2 or not self.config.use_fast_ma_filter
        up = self._trend == 1 and fast_ok_long and redbars
        dn = self._trend == -1 and fast_ok_short and greenbars
        up2 = high < center and high < center2 and color == -1
        up3 = False
        if len(self._opens) >= 2 and self._len_sma.initialized and self._fast_rsi.value is not None:
            body_min = min(self._opens[-1], self._closes[-1])
            prev_body_min = min(self._opens[-2], self._closes[-2])
            dev = abs(close - float(self._mac.value)) if self._mac.initialized else 0.0
            up3 = (
                close < open_
                and dev > float(self._len_sma.value) * 3.0
                and body_min < prev_body_min
                and self._fast_rsi.value < 10.0
            )
        long_sig = up or (up2 and self.config.need_extreme) or up3
        short_sig = dn
        return (long_sig, short_sig) if trade else (False, False)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._src_window.clear()
        self._fast_window.clear()
        self._highs.clear()
        self._lows.clear()
        self._opens.clear()
        self._closes.clear()
        self._bar_colors.clear()
        self._mac.reset()
        self._len_sma.reset()
        self._fast_rsi.reset()
        self._trend = 0
        self._prev_center = None
        self._prev_low = None
        self._prev_high = None

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _safety_step(index: int, *, base_dev: float, step_scale: float) -> float:
    """Mirror Pine ``step(i)`` cumulative deviation fractions."""
    if index <= 0:
        return 0.0
    total = base_dev
    current = base_dev
    for _ in range(1, index):
        current *= step_scale
        total += current
    return total


def _safety_price(anchor_close: float, index: int, *, base_dev: float, step_scale: float) -> float:
    return anchor_close * (1.0 - _safety_step(index, base_dev=base_dev, step_scale=step_scale))


def _safety_notional(index: int, *, base_quote: float, volume_scale: float) -> float:
    return base_quote * (volume_scale ** (index - 1))


class MaCrossGradualWeightedDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 50
    target_profit_pct: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 15.0
    max_safety_orders: PositiveInt = 10
    price_deviation_pct: PositiveFloat = 0.4
    safety_volume_scale: PositiveFloat = 1.8
    safety_step_scale: PositiveFloat = 1.19
    base_order_quote: PositiveFloat = 10.0
    safety_order_quote: PositiveFloat = 20.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class MaCrossGradualWeightedDcaLong(Strategy):
    """SMA cross long with graduated weighted DCA safety legs.

    FMZ index 4875 (Quantized-Gradual-Weighted-DCA-Trading-Strategy.md). Long-only
    deal starts on SMA(5) crossing above SMA(50); Pine labels the slow line HMA
    but the executable block uses ``ta.sma`` for both. Safety adds trigger on
    stepped drawdowns with scaled quote notionals; exit at average take-profit or
    stop from the deepest safety line. Safety anchors use prior-bar close
    (``close[1]``). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Review
    2026-08-20: anchor was current close; fixed to ``close[1]``.
    """

    def __init__(self, config: MaCrossGradualWeightedDcaLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
        self._anchor_close = 0.0
        self._filled_safety = 0
        self._in_deal = False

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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        anchor_ref = self._prev_close
        if self.portfolio.is_net_long(trade_id):
            self._manage_exit(high=high, low=low)
            if not self.portfolio.is_net_long(trade_id):
                self._reset_deal()
        entry = self._advance(bar, trade=True)
        if entry and not self._in_deal and not self.portfolio.is_net_long(trade_id) and not self._has_pending():
            self._anchor_close = anchor_ref if anchor_ref is not None else close
            self._filled_safety = 0
            if self._enter_quote(OrderSide.BUY, close, float(self.config.base_order_quote)):
                self._in_deal = True

        if self.portfolio.is_net_long(trade_id) and self._anchor_close > 0.0:
            self._maybe_safety(low=low, close=close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        crossed = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and self._prev_fast is not None
            and self._prev_slow is not None
        ):
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            crossed = _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            self._prev_fast = fast
            self._prev_slow = slow
        elif self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        self._prev_close = close
        if not trade or not self._fast.initialized or not self._slow.initialized:
            return None
        return crossed

    def _maybe_safety(self, *, low: float, close: float) -> None:
        if self._has_pending():
            return
        base_dev = float(self.config.price_deviation_pct) / 100.0
        step_scale = float(self.config.safety_step_scale)
        for index in range(self._filled_safety + 1, int(self.config.max_safety_orders) + 1):
            trigger = _safety_price(
                self._anchor_close,
                index,
                base_dev=base_dev,
                step_scale=step_scale,
            )
            if low <= trigger:
                quote = _safety_notional(
                    index,
                    base_quote=float(self.config.safety_order_quote),
                    volume_scale=float(self.config.safety_volume_scale),
                )
                self._filled_safety = index
                self._enter_quote(OrderSide.BUY, close, quote)
                break

    def _manage_exit(self, *, high: float, low: float) -> None:
        trade_id = self.config.instrument_id
        # ``portfolio.net_position`` is a signed Decimal; the entry price lives on the position record.
        positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        if not positions:
            return
        avg = float(positions[0].avg_px_open)
        tp = avg * (1.0 + float(self.config.target_profit_pct) / 100.0)
        deepest = _safety_price(
            self._anchor_close,
            int(self.config.max_safety_orders),
            base_dev=float(self.config.price_deviation_pct) / 100.0,
            step_scale=float(self.config.safety_step_scale),
        )
        sl = deepest * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        if high >= tp or low <= sl:
            self.close_all_positions(trade_id, reduce_only=True)

    def _enter_quote(self, side: OrderSide, price: float, quote: float) -> bool:
        assert self.instrument is not None
        raw = quote / (price * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return False
        if quantity.as_double() <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reset_deal(self) -> None:
        self._anchor_close = 0.0
        self._filled_safety = 0
        self._in_deal = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_close = None
        self._reset_deal()

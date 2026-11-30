from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.fib_pivot_macd_rsi_pyramid_flip.signals import (
    FIB_RATIOS,
    PyramidSignalState,
    crossed_over,
    crossed_under,
    fib_price,
    pivot_levels,
)


class FibPivotMacdRsiPyramidFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_length: PositiveInt = 14
    rsi_length: PositiveInt = 45
    rsi_long_max: PositiveFloat = 90.0
    rsi_short_min: PositiveFloat = 10.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    tp_offset_pct: PositiveFloat = 0.0003
    sl_offset_pct: PositiveFloat = 0.00015
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class FibPivotMacdRsiPyramidFlip(Strategy):
    """Fib pivot MACD/RSI pyramid entries with short-leg bracket exits.

    FMZ index 4141 (Multi-Level-Balanced-Quantitative-Trading-Strategy.md).
    Primary long/short on fib0/fib6 cross with MACD delta and RSI slope filters;
    pyramid long1-long3 / short1-short3; short legs close on percent TP/SL offsets
  (Pine tp=30/sl=15 points → 0.03%/0.015% at ~100k). Long exits commented out in Pine.
    HTF ``request.security`` 5m fib shift omitted (daily fib used). Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    2026-08-18: fix pyramid [1] crossover timing; per-leg short TP/SL vs close_all.
    """

    def __init__(self, config: FibPivotMacdRsiPyramidFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=int(config.pivot_length) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.pivot_length) + 5)
        self._rsi_hist: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._state = PyramidSignalState()
        self._short_opens: dict[str, float] = {}
        self._short_leg_mults: dict[str, float] = {}
        self._short_opened_this_bar: set[str] = set()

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
        if self._has_pending():
            return
        ctx = self._advance(bar, trade=True)
        if ctx is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = ctx["close"]
        signals = ctx["signals"]
        self._short_opened_this_bar.clear()

        for tag, open_px in list(self._short_opens.items()):
            tp = open_px * (1.0 - float(self.config.tp_offset_pct))
            sl = open_px * (1.0 + float(self.config.sl_offset_pct))
            if low <= tp or high >= sl:
                mult = self._short_leg_mults.get(tag, 1.0)
                self._reduce_short_leg(mult)
                self._short_opens.pop(tag, None)
                self._short_leg_mults.pop(tag, None)
                if not self.portfolio.is_net_short(self.config.instrument_id):
                    self._short_opens.clear()
                    self._short_leg_mults.clear()
                return

        mult_map = {
            "long_signal": 1.0,
            "short_signal": 1.0,
            "long1_signal": 2.0,
            "short1_signal": 2.0,
            "long2_signal": 4.0,
            "short2_signal": 4.0,
            "long3_signal": 8.0,
            "short3_signal": 8.0,
        }
        for key, mult in mult_map.items():
            if not signals.get(key):
                continue
            side = OrderSide.BUY if key.startswith("long") else OrderSide.SELL
            self._enter(side, close, mult)
            if side == OrderSide.SELL:
                tag = key.replace("_signal", "")
                self._short_opens[tag] = close
                self._short_leg_mults[tag] = mult
                self._short_opened_this_bar.add(tag)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        prev_close = self._prev_close

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        if self._rsi.initialized:
            self._rsi_hist.append(float(self._rsi.value))

        if (
            not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or not self._rsi.initialized
            or prev_close is None
            or len(self._rsi_hist) < 3
            or len(self._highs) < int(self.config.pivot_length)
        ):
            self._prev_close = close
            return None

        macd = float(self._ema_fast.value) - float(self._ema_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            self._prev_close = close
            return None
        delta = macd - float(self._macd_signal.value)
        vrsi = float(self._rsi.value)
        rsi_vals = list(self._rsi_hist)
        vrsiup = rsi_vals[-1] > rsi_vals[-2] > rsi_vals[-3]
        vrsidown = rsi_vals[-1] < rsi_vals[-2] < rsi_vals[-3]
        g = delta > 0 and vrsi < float(self.config.rsi_long_max) and vrsiup
        r = delta < 0 and vrsi > float(self.config.rsi_short_min) and vrsidown

        hpivot, lpivot = pivot_levels(self._highs, self._lows, int(self.config.pivot_length))
        fibs = tuple(fib_price(hpivot, lpivot, ratio) for ratio in FIB_RATIOS)

        long_cond = crossed_over(prev_close, fibs[0], close, fibs[0]) and g
        short_cond = crossed_under(prev_close, fibs[6], close, fibs[6]) and r

        signals = self._state.update(
            close=close,
            prev_close=prev_close,
            fibs=fibs,
            long_cond=long_cond,
            short_cond=short_cond,
            g=g,
            r=r,
            open_px=open_px,
        )
        self._prev_close = close
        if not trade:
            return None
        return {"close": close, "signals": signals}

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _reduce_short_leg(self, mult: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        pos = positions[0]
        if not pos.is_short:
            return
        leg_qty = self._qty(float(pos.avg_px_open), mult)
        if leg_qty is None:
            return
        if float(leg_qty) >= float(pos.quantity):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=leg_qty,
                reduce_only=True,
            ),
        )

    def _enter(self, side: OrderSide, price: float, mult: float) -> None:
        qty = self._qty(price, mult)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float, mult: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None
        raw = balance.as_double() * self.config.notional_fraction * mult / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._state = PyramidSignalState()
        self._short_opens.clear()
        self._short_leg_mults.clear()
        self._short_opened_this_bar.clear()

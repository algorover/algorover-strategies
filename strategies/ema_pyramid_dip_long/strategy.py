from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class EmaPyramidDipLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    qty1: PositiveInt = 5
    qty2: PositiveInt = 10
    qty3: PositiveInt = 15
    qty4: PositiveInt = 20
    pyramiding: PositiveInt = 2
    profit_pct: PositiveFloat = 1.0
    notional_fraction: PositiveFloat = 0.05
    warmup_days: PositiveInt = 120


class EmaPyramidDipLong(Strategy):
    """Multi-tier EMA dip pyramid long with dual EMA10 profit exits.

    FMZ index 3242 (Trend-Following-Strategy-Based-on-Moving-Averages.md).
    Executable Pine scales four ``strategy.entry`` legs by ``qty * pyramiding``
    on bearish dip tiers between EMA20/50/100/200 with ``close < open`` and
    ``close < low[1]``; all legs share two ``strategy.close`` exit groups gated
    by >=1% profit, EMA10 dominance, and bearish confirmation bars. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. NETTING sums tier notionals via
    ``notional_fraction * qty * pyramiding / 100`` per leg.

    Changelog 2026-08-14: entry bear filter uses ``close < low[1]`` only (Pine
    buy legs); exit legs still require ``close < low[1]`` and ``close < low[2]``.
    Same-bar order matches Pine (entries before closes).
    """

    def __init__(self, config: EmaPyramidDipLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema10 = ExponentialMovingAverage(10)
        self._ema20 = ExponentialMovingAverage(20)
        self._ema50 = ExponentialMovingAverage(50)
        self._ema100 = ExponentialMovingAverage(100)
        self._ema200 = ExponentialMovingAverage(200)
        self._lows: deque[float] = deque(maxlen=3)
        self._closes: deque[float] = deque(maxlen=3)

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
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        buy1, buy2, buy3, buy4, exit_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if buy1:
            self._enter_tier(close, int(self.config.qty1))
        if buy2:
            self._enter_tier(close, int(self.config.qty2))
        if buy3:
            self._enter_tier(close, int(self.config.qty3))
        if buy4:
            self._enter_tier(close, int(self.config.qty4))

        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._lows.append(low)
        self._closes.append(close)
        for ema in (self._ema10, self._ema20, self._ema50, self._ema100, self._ema200):
            ema.update_raw(close)
        if not all(
            ema.initialized
            for ema in (self._ema10, self._ema20, self._ema50, self._ema100, self._ema200)
        ):
            return None
        if len(self._lows) < 3 or len(self._closes) < 3:
            return None

        ema10 = float(self._ema10.value)
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema100 = float(self._ema100.value)
        ema200 = float(self._ema200.value)
        prev_close = self._closes[-2]
        prev_low = self._lows[-2]
        prev2_low = self._lows[-3]
        entry_bear = close < open_px and close < prev_low
        exit_bear = entry_bear and close < prev2_low
        ema10_dominant = (
            ema10 > ema20 and ema10 > ema50 and ema10 > ema100 and ema10 > ema200
        )

        buy1 = close < ema20 and close > ema50 and entry_bear
        buy2 = close < ema50 and close > ema100 and entry_bear
        buy3 = close < ema100 and close > ema200 and entry_bear
        buy4 = close < ema200 and entry_bear

        if not trade:
            return buy1, buy2, buy3, buy4, False

        entry_px = self._entry_price()
        profit_ok = entry_px is not None and entry_px * (1.0 + float(self.config.profit_pct) / 100.0) <= close
        exit1 = (
            profit_ok
            and close > ema10
            and ema10_dominant
            and exit_bear
        )
        exit2 = (
            profit_ok
            and close < ema10
            and prev_close > ema10
            and close < prev_close
            and ema10_dominant
            and exit_bear
        )
        return buy1, buy2, buy3, buy4, exit1 or exit2

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter_tier(self, price: float, qty_units: int) -> None:
        scale = qty_units * int(self.config.pyramiding) / 100.0
        quantity = self._qty(price, scale)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, scale: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction * scale / (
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
        for ema in (self._ema10, self._ema20, self._ema50, self._ema100, self._ema200):
            ema.reset()
        self._lows.clear()
        self._closes.clear()

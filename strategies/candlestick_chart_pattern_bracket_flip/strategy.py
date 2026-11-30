from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def detect_pattern_signals(bars: list[OhlcBar]) -> tuple[bool, bool]:
    """Return long/short booleans matching Pine pattern OR groups."""
    if len(bars) < 2:
        return False, False

    b0, b1 = bars[-1], bars[-2]
    b2 = bars[-3] if len(bars) >= 3 else b1
    o, h, l, c = b0.open, b0.high, b0.low, b0.close
    o1, c1 = b1.open, b1.close
    o2, c2 = b2.open, b2.close

    span = max(h - l, 1e-9)
    lower_wick_ratio = min((c - l) / (0.001 + span), (o - l) / (0.001 + span))

    bullish_engulfing = c > o1 and o < c1
    bearish_engulfing = c < o1 and o > c1
    hammer = span > 2.0 * (o - c) and lower_wick_ratio > 0.6
    hanging_man = hammer and c < o
    doji = abs(c - o) <= 0.1 * span
    morning_star = (
        c2 < o2
        and c1 > o1
        and c > o
        and c > c2
        and o1 > c2
    )
    evening_star = (
        c2 > o2
        and c1 < o1
        and c < o
        and c < c2
        and o1 < c2
    )
    piercing_line = c > o and c1 < o1 and c > o1 and o < c1
    dark_cloud = c < o and c1 > o1 and c < o1 and o > c1
    bullish_harami = c > o1 and o < c1 and c > o and c1 > o
    bearish_harami = c < o1 and o > c1 and c < o and c1 < o

    double_top = b2.high > b1.high and b1.high < h and c < o1
    double_bottom = b2.low < b1.low and b1.low > l and c > o1
    inverse_hs = b2.low < b1.low and b1.low > l and c > o1
    head_shoulders = b2.high > b1.high and b1.high < h and c < o1

    long_sig = (
        bullish_engulfing
        or hammer
        or morning_star
        or piercing_line
        or bullish_harami
        or double_bottom
        or inverse_hs
    )
    short_sig = (
        bearish_engulfing
        or hanging_man
        or evening_star
        or dark_cloud
        or bearish_harami
        or double_top
        or head_shoulders
    )
    _ = doji  # plot-only in Pine strategy entries
    return long_sig, short_sig


def bracket_pcts_from_bar(bar: OhlcBar) -> tuple[float, float]:
    """Convert Pine ``low-10`` / ``high+10`` to bar-range-relative pct (B-class)."""
    close = max(bar.close, 1e-9)
    stop_pct = max((close - bar.low) / close + 0.003, 0.005)
    take_pct = max((bar.high - close) / close + 0.003, 0.005)
    return min(stop_pct, 0.15), min(take_pct, 0.15)


class CandlestickChartPatternBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class CandlestickChartPatternBracketFlip(Strategy):
    """Candlestick and chart-pattern OR entries with bar-range bracket exits.

    FMZ index 5186 (综合K线图形态与趋势线技术分析策略-Comprehensive-Candlestick-and-Trendline-Pattern-Analysis-Strategy.md).
    Long/short on engulfing, hammer, stars, harami, double top/bottom and H&S variants.
    Pine ``stop=low-10`` / ``limit=high+10`` converted to entry-relative pct from signal
    bar range (B-class). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: CandlestickChartPatternBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[OhlcBar] = deque(maxlen=3)
        self._stop_price = 0.0
        self._take_price = 0.0
        self._bracket_side = 0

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
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        ohlc = self._append_bar(bar)
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
                is_long = is_short = False

        long_sig, short_sig = detect_pattern_signals(list(self._bars))
        if long_sig or short_sig:
            stop_pct, take_pct = bracket_pcts_from_bar(ohlc)
            if long_sig and not is_long:
                if is_short:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._clear_bracket()
                self._arm_bracket(long=True, entry=close, stop_pct=stop_pct, take_pct=take_pct)
                if not self._has_pending():
                    self._enter(OrderSide.BUY, close)
            elif short_sig and not is_short:
                if is_long:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._clear_bracket()
                self._arm_bracket(long=False, entry=close, stop_pct=stop_pct, take_pct=take_pct)
                if not self._has_pending():
                    self._enter(OrderSide.SELL, close)
        elif is_long or is_short:
            stop_pct, take_pct = bracket_pcts_from_bar(ohlc)
            side = 1 if is_long else -1
            self._arm_bracket(
                long=is_long,
                entry=close,
                stop_pct=stop_pct,
                take_pct=take_pct,
            )
            self._bracket_side = side

    def _append_bar(self, bar: Bar) -> OhlcBar:
        ohlc = OhlcBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self._bars.append(ohlc)
        return ohlc

    def _arm_bracket(self, *, long: bool, entry: float, stop_pct: float, take_pct: float) -> None:
        if long:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_price = entry * (1.0 + take_pct)
            self._bracket_side = 1
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_price = entry * (1.0 - take_pct)
            self._bracket_side = -1

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_price = 0.0
        self._bracket_side = 0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._bracket_side == 0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_price
        return high >= self._stop_price or low <= self._take_price

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
                strategy_slug="candlestick-chart-pattern-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candlestick-chart-pattern-bracket-flip", instrument_id=str(self.config.instrument_id),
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
        self._bars.clear()
        self._clear_bracket()

        return True

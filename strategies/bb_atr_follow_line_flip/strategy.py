from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class _FollowLineTracker:
    """BB breakout follow-line ratchet and trend direction."""

    def __init__(
        self,
        bb_length: int,
        bb_mult: float,
        atr_length: int,
        use_atr_filter: bool,
    ) -> None:
        self._bb_length = bb_length
        self._bb_mult = bb_mult
        self._use_atr_filter = use_atr_filter
        self._closes: deque[float] = deque(maxlen=bb_length + 2)
        self._atr = _WilderAtr(atr_length)
        self.follow_line: float | None = None
        self.prev_follow_line: float | None = None
        self.trend = 0
        self.prev_trend = 0

    def update(self, high: float, low: float, close: float) -> bool:
        self._closes.append(close)
        atr_val = self._atr.update(high, low, close)
        stdev = _pine_stdev(self._closes, self._bb_length)
        if stdev is None or atr_val is None:
            return False

        basis = sum(list(self._closes)[-self._bb_length:]) / self._bb_length
        dev = self._bb_mult * stdev
        upper = basis + dev
        lower = basis - dev

        if close > upper:
            bb_signal = 1
        elif close < lower:
            bb_signal = -1
        else:
            bb_signal = 0

        temp_follow: float | None = None
        if bb_signal == 1:
            temp_follow = low - atr_val if self._use_atr_filter else low
        elif bb_signal == -1:
            temp_follow = high + atr_val if self._use_atr_filter else high

        prev_line = self.follow_line
        if bb_signal == 1 and temp_follow is not None:
            self.follow_line = (
                temp_follow
                if prev_line is None
                else max(temp_follow, prev_line)
            )
        elif bb_signal == -1 and temp_follow is not None:
            self.follow_line = (
                temp_follow
                if prev_line is None
                else min(temp_follow, prev_line)
            )
        elif prev_line is not None:
            self.follow_line = prev_line

        self.prev_follow_line = prev_line
        self.prev_trend = self.trend

        line = self.follow_line
        prev = self.prev_follow_line
        if line is not None and prev is not None:
            if line > prev:
                self.trend = 1
            elif line < prev:
                self.trend = -1
            else:
                self.trend = self.prev_trend
        elif line is not None and prev is None:
            self.trend = bb_signal if bb_signal != 0 else 0
        elif line is None:
            self.trend = 0

        return True

    def reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self.follow_line = None
        self.prev_follow_line = None
        self.trend = 0
        self.prev_trend = 0


class BbAtrFollowLineFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-MONTH-LAST-EXTERNAL"
    use_htf_confirmation: bool = False
    atr_period: PositiveInt = 10
    bb_period: PositiveInt = 42
    bb_deviation: PositiveFloat = 1.0
    use_atr_filter: bool = True
    warmup_days: PositiveInt = 90


class BbAtrFollowLineFlip(Strategy):
    """BB breakout follow-line trend flip with optional HTF confirmation.

    FMZ index 4449 (Bollinger-Bands-and-ATR-Dynamic-Trend-Following-Strategy-Multi-
    Timeframe-Quantitative-Trading-System.md). Pine: BB breach sets follow-line ratchet
    from low/high ± ATR; long when trade-TF trend crosses up from <=0 with optional
  HTF trend==1; short symmetric; exit when trade or HTF trend flips against position.
    HTF confirmation defaults off in Pine.     Source ``period: 2d`` → ``1-DAY-LAST-EXTERNAL`` (Binance no 2d).
    Changelog 2026-08-19: review — ``bb_period``/``atr_period`` doubled after 2d→1d remap.
    """

    def __init__(self, config: BbAtrFollowLineFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        bb_len = int(config.bb_period)
        atr_len = int(config.atr_period)
        bb_mult = float(config.bb_deviation)
        use_atr = bool(config.use_atr_filter)
        self._trade = _FollowLineTracker(bb_len, bb_mult, atr_len, use_atr)
        self._htf = _FollowLineTracker(bb_len, bb_mult, atr_len, use_atr)
        self._htf_trend = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.config.use_htf_confirmation:
            self.request_bars(self.htf_bar_type, start=start)
            self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_trade(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        if not self._advance_trade(bar, trade=True) or self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        trend = self._trade.trend
        prev_trend = self._trade.prev_trend
        htf_trend = self._htf_trend if self.config.use_htf_confirmation else 0

        long_cond = prev_trend <= 0 and trend == 1
        short_cond = prev_trend >= 0 and trend == -1
        htf_long = not self.config.use_htf_confirmation or htf_trend == 1
        htf_short = not self.config.use_htf_confirmation or htf_trend == -1

        if is_long and (trend == -1 or htf_trend == -1):
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if is_short and (trend == 1 or htf_trend == 1):
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        close = bar.close.as_double()
        if htf_long and long_cond and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif htf_short and short_cond and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance_htf(self, bar: Bar) -> None:
        if self._htf.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        ):
            self._htf_trend = self._htf.trend

    def _advance_trade(self, bar: Bar, *, trade: bool) -> bool:
        return self._trade.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        # 只为增加敞口的订单计算数量，平仓仍由实际持仓驱动。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bb-atr-follow-line-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bb-atr-follow-line-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        if self.config.use_htf_confirmation:
            self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._trade.reset()
        self._htf.reset()
        self._htf_trend = 0

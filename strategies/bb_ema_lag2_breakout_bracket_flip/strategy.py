from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class _PineEma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._alpha = 2.0 / (length + 1.0)
        self._pending: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            return self.value
        self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class BbEmaLag2BreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 3.0
    wick_buffer_frac: PositiveFloat = 0.05
    warmup_days: PositiveInt = 90


class BbEmaLag2BreakoutBracketFlip(Strategy):
    """Two-bar-ago EMA-band cross, then reverse through that wick with RR bracket.

    FMZ index 4502 (布林带趋势突破交易策略Bollinger-Bands-Breakout-Trend-Trading-
    Strategy.md). Stores ``low[2]`` when ``close[2] > upper[2]`` and ``high[2]``
    when ``close[2] < lower[2]`` (Pine ``var`` persists until overwritten). Long
    when ``high`` exceeds the stored lower-cross high; short when ``low`` breaks
    the stored upper-cross low. Stop is 5% of the bar range beyond the wick;
    take profit is ``risk_reward_ratio`` times risk. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``. BB basis is EMA, stdev is Pine population stdev.
    """

    def __init__(self, config: BbEmaLag2BreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = _PineEma(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rows: deque[tuple[float, float, float, float, float]] = deque(maxlen=5)
        self._upper_cross_low: float | None = None
        self._lower_cross_high: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        if signals is None:
            return
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long or is_short:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False
        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            if not is_long and not self._has_pending():
                self._enter(OrderSide.BUY, close)
                is_long = True
            if is_long:
                stop, take = self._long_bracket(high, low, close)
                self._stop_price = stop
                self._take_profit_price = take
        if short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            if not is_short and not self._has_pending():
                self._enter(OrderSide.SELL, close)
                is_short = True
            if is_short:
                stop, take = self._short_bracket(high, low, close)
                self._stop_price = stop
                self._take_profit_price = take

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        ema = self._ema.update(close)
        bb_len = int(self.config.bb_length)
        if ema is None or len(self._closes) < bb_len:
            return None
        window = list(self._closes)
        stdev = sqrt(sum((x - sum(window) / bb_len) ** 2 for x in window) / bb_len)
        upper = ema + float(self.config.bb_mult) * stdev
        lower = ema - float(self.config.bb_mult) * stdev
        self._rows.append((high, low, close, upper, lower))
        if len(self._rows) >= 3:
            two_high, two_low, two_close, two_upper, two_lower = self._rows[-3]
            if two_close > two_upper:
                self._upper_cross_low = two_low
            if two_close < two_lower:
                self._lower_cross_high = two_high
        if not trade:
            return False, False
        long_sig = self._lower_cross_high is not None and high > self._lower_cross_high
        short_sig = self._upper_cross_low is not None and low < self._upper_cross_low
        return long_sig, short_sig

    def _long_bracket(self, high: float, low: float, close: float) -> tuple[float, float]:
        stop = low - (high - low) * float(self.config.wick_buffer_frac)
        take = close + (close - stop) * float(self.config.risk_reward_ratio)
        return stop, take

    def _short_bracket(self, high: float, low: float, close: float) -> tuple[float, float]:
        stop = high + (high - low) * float(self.config.wick_buffer_frac)
        take = close - (stop - close) * float(self.config.risk_reward_ratio)
        return stop, take

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-ema-lag2-breakout-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ema-lag2-breakout-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._closes.clear()
        self._rows.clear()
        self._upper_cross_low = None
        self._lower_cross_high = None
        self._clear_brackets()

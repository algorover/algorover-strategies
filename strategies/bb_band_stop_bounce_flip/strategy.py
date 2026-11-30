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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbBandStopBounceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_lookback: PositiveInt = 1
    warmup_days: PositiveInt = 30


class BbBandStopBounceFlip(Strategy):
    """BB close-through-band arms a stop bounce; exit when close crosses basis.

    FMZ index 4478 (布林带均线交叉策略Bollinger-Band-Moving-Average-Crossover-Strategy.md).
    Pine: ``crossover(lower, close)`` arms ``strategy.entry('long', stop=highest(high,1))``
    and cancels when ``close > lower``; ``crossunder(upper, close)`` arms a short
    stop at ``lowest(low,1)`` and cancels when ``close < upper``. Exits:
    ``close > basis`` closes long, ``close < basis`` closes short. EMA200 is
    computed in source but never used by ``entry``/``close``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Buy-stop / sell-stop approximated
    when the next bar's high/low reaches the armed level.
    """

    def __init__(self, config: BbBandStopBounceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        lookback = int(config.stop_lookback)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._buy_stop_price: float | None = None
        self._sell_stop_price: float | None = None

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
        self._trigger_resting_stops(bar)
        state = self._advance(bar, trade=True)
        if state is None:
            return
        basis, upper, lower, arm_long, arm_short = state
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if arm_long:
            self._buy_stop_price = max(self._highs)
        if close > lower:
            self._buy_stop_price = None
        if is_long and close > basis:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False

        if arm_short:
            self._sell_stop_price = min(self._lows)
        if close < upper:
            self._sell_stop_price = None
        if is_short and close < basis:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None

        window = list(self._closes)
        basis = sum(window) / bb_len
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if prev_close is None or prev_upper is None or prev_lower is None:
            return None

        arm_long = _crossed_over(prev_lower, prev_close, lower, close)
        arm_short = _crossed_under(prev_upper, prev_close, upper, close)
        if not trade:
            return basis, upper, lower, False, False
        return basis, upper, lower, arm_long, arm_short

    def _trigger_resting_stops(self, bar: Bar) -> None:
        if self._has_pending():
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        buy_hit = self._buy_stop_price is not None and high >= self._buy_stop_price
        sell_hit = self._sell_stop_price is not None and low <= self._sell_stop_price
        if buy_hit and sell_hit:
            buy_distance = abs(open_price - self._buy_stop_price)
            sell_distance = abs(open_price - self._sell_stop_price)
            if buy_distance <= sell_distance:
                self._fill_stop(OrderSide.BUY, self._buy_stop_price)
                self._buy_stop_price = None
            else:
                self._fill_stop(OrderSide.SELL, self._sell_stop_price)
                self._sell_stop_price = None
        elif buy_hit:
            self._fill_stop(OrderSide.BUY, self._buy_stop_price)
            self._buy_stop_price = None
        elif sell_hit:
            self._fill_stop(OrderSide.SELL, self._sell_stop_price)
            self._sell_stop_price = None

    def _fill_stop(self, side: OrderSide, trigger_price: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(trade_id, reduce_only=True)
        self._enter(side, trigger_price)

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
            emit_order_sizing_rejection(strategy_slug='bb-band-stop-bounce-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-band-stop-bounce-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._buy_stop_price = None
        self._sell_stop_price = None

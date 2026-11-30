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
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class BbAtrFibGridTrendFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    fib1: PositiveFloat = 1.236
    fib2: PositiveFloat = 2.382
    fib3: PositiveFloat = 3.618
    fib4: PositiveFloat = 4.236
    fast_ema_length: PositiveInt = 25
    slow_sma_length: PositiveInt = 200
    buy1_ema_length: PositiveInt = 100
    buy_grid_ema_length: PositiveInt = 80
    sell_ema_length: PositiveInt = 200
    sell_close_sma_length: PositiveInt = 220
    warmup_days: PositiveInt = 30


class BbAtrFibGridTrendFlip(Strategy):
    """SMA plus ATR Fibonacci grid entries gated by EMA/SMA trend, pinbar exits.

    FMZ index 4512 (布林波段双均线追踪网格策略Bollinger-Fibonacci-Grid-Tracking-Trend-Strategy.md).
    Long when close crosses under any SMA±ATR×fib lower rail while EMA25 > SMA200 and
    close is above EMA100 (level 1) or EMA80 (levels 2–4). Short when close crosses
    over any upper rail while SMA200 > EMA25 and close is below EMA200. Long close on
    bear pinbar or close crossunder SMA200; short close on bull pinbar or close
    crossover SMA220. Pine ``inTradeWindow`` is hardcoded true. ``strategy.order``
    same-id pyramiding is omitted (TV default pyramiding 1). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbAtrFibGridTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = max(
            int(config.bb_length),
            int(config.slow_sma_length),
            int(config.sell_close_sma_length),
        )
        self._closes: deque[float] = deque(maxlen=window)
        self._atr = WilderAtr(int(config.bb_length))
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_buy1 = ExponentialMovingAverage(int(config.buy1_ema_length))
        self._ema_buy_grid = ExponentialMovingAverage(int(config.buy_grid_ema_length))
        self._ema_sell = ExponentialMovingAverage(int(config.sell_ema_length))
        self._prev_close: float | None = None
        self._prev_bott1: float | None = None
        self._prev_bott2: float | None = None
        self._prev_bott3: float | None = None
        self._prev_bott4: float | None = None
        self._prev_top1: float | None = None
        self._prev_top2: float | None = None
        self._prev_top3: float | None = None
        self._prev_top4: float | None = None
        self._prev_sma_slow: float | None = None
        self._prev_sma_close: float | None = None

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
        enter_long, close_long, enter_short, close_short = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pending = self._has_pending()

        if enter_long and not pending:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
            is_long = True
        if close_long and (is_long or self.portfolio.is_net_long(self.config.instrument_id)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if enter_short and not pending:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
            is_short = True
        if close_short and (is_short or self.portfolio.is_net_short(self.config.instrument_id)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _sma(self, length: int) -> float | None:
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        return sum(window) / length

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_bott = (
            self._prev_bott1,
            self._prev_bott2,
            self._prev_bott3,
            self._prev_bott4,
        )
        prev_top = (
            self._prev_top1,
            self._prev_top2,
            self._prev_top3,
            self._prev_top4,
        )
        prev_sma_slow = self._prev_sma_slow
        prev_sma_close = self._prev_sma_close

        self._closes.append(close)
        self._atr.update(high, low, close)
        self._ema_fast.update_raw(close)
        self._ema_buy1.update_raw(close)
        self._ema_buy_grid.update_raw(close)
        self._ema_sell.update_raw(close)
        sma_mid = self._sma(int(self.config.bb_length))
        sma_slow = self._sma(int(self.config.slow_sma_length))
        sma_close = self._sma(int(self.config.sell_close_sma_length))
        ready = (
            self._atr.initialized
            and self._ema_fast.initialized
            and self._ema_buy1.initialized
            and self._ema_buy_grid.initialized
            and self._ema_sell.initialized
            and sma_mid is not None
            and sma_slow is not None
            and sma_close is not None
        )
        if not ready or self._atr.value is None:
            return False, False, False, False

        atr = float(self._atr.value)
        bott1 = sma_mid - atr * float(self.config.fib1)
        bott2 = sma_mid - atr * float(self.config.fib2)
        bott3 = sma_mid - atr * float(self.config.fib3)
        bott4 = sma_mid - atr * float(self.config.fib4)
        top1 = sma_mid + atr * float(self.config.fib1)
        top2 = sma_mid + atr * float(self.config.fib2)
        top3 = sma_mid + atr * float(self.config.fib3)
        top4 = sma_mid + atr * float(self.config.fib4)

        self._prev_close = close
        self._prev_bott1 = bott1
        self._prev_bott2 = bott2
        self._prev_bott3 = bott3
        self._prev_bott4 = bott4
        self._prev_top1 = top1
        self._prev_top2 = top2
        self._prev_top3 = top3
        self._prev_top4 = top4
        self._prev_sma_slow = sma_slow
        self._prev_sma_close = sma_close

        if (
            not trade
            or prev_close is None
            or any(v is None for v in prev_bott)
            or any(v is None for v in prev_top)
            or prev_sma_slow is None
            or prev_sma_close is None
        ):
            return False, False, False, False

        ema_fast = float(self._ema_fast.value)
        ema_buy1 = float(self._ema_buy1.value)
        ema_buy_grid = float(self._ema_buy_grid.value)
        ema_sell = float(self._ema_sell.value)
        long_trend = ema_fast > sma_slow
        short_trend = sma_slow > ema_fast
        buy1 = _crossed_under(prev_close, prev_bott[0], close, bott1) and long_trend and close > ema_buy1
        buy2 = _crossed_under(prev_close, prev_bott[1], close, bott2) and long_trend and close > ema_buy_grid
        buy3 = _crossed_under(prev_close, prev_bott[2], close, bott3) and long_trend and close > ema_buy_grid
        buy4 = _crossed_under(prev_close, prev_bott[3], close, bott4) and long_trend and close > ema_buy_grid
        range_ = high - low
        bear_pin = range_ > 0.0 and (
            (close > open_ and (high - close) > 0.7 * range_)
            or (close < open_ and (high - open_) > 0.7 * range_)
        )
        bull_pin = range_ > 0.0 and (
            (close > open_ and (open_ - low) > 0.6 * range_)
            or (close < open_ and (close - low) > 0.9 * range_)
        )
        enter_long = buy1 or buy2 or buy3 or buy4
        close_long = bear_pin or _crossed_under(prev_close, prev_sma_slow, close, sma_slow)
        sell1 = _crossed_over(prev_close, prev_top[0], close, top1) and short_trend and close < ema_sell
        sell2 = _crossed_over(prev_close, prev_top[1], close, top2) and short_trend and close < ema_sell
        sell3 = _crossed_over(prev_close, prev_top[2], close, top3) and short_trend and close < ema_sell
        sell4 = _crossed_over(prev_close, prev_top[3], close, top4) and short_trend and close < ema_sell
        enter_short = sell1 or sell2 or sell3 or sell4
        close_short = bull_pin or _crossed_over(prev_close, prev_sma_close, close, sma_close)
        return enter_long, close_long, enter_short, close_short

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
        # 开仓统一经过当前权益与已占用敞口门禁，退出路径不复用此 sizing。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bb-atr-fib-grid-trend-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bb-atr-fib-grid-trend-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._ema_fast.reset()
        self._ema_buy1.reset()
        self._ema_buy_grid.reset()
        self._ema_sell.reset()
        self._prev_close = None
        self._prev_bott1 = None
        self._prev_bott2 = None
        self._prev_bott3 = None
        self._prev_bott4 = None
        self._prev_top1 = None
        self._prev_top2 = None
        self._prev_top3 = None
        self._prev_top4 = None
        self._prev_sma_slow = None
        self._prev_sma_close = None

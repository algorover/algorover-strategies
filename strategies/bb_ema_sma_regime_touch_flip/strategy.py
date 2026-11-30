from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class BbEmaSmaRegimeTouchFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.3
    trend_sma_length: PositiveInt = 200
    long_exit_sma_length: PositiveInt = 300
    short_exit_sma_length: PositiveInt = 250
    warmup_days: PositiveInt = 90


class BbEmaSmaRegimeTouchFlip(Strategy):
    """EMA-basis BB touches gated by SMA200 regime, with SMA 250/300 exits.

    FMZ index 4471 (布林带反转趋势策略Bollinger-Bands-Reversal-Trend-Strategy.md).
    Pine BB middle is ``ta.ema`` not SMA. Long regime when upper, basis, and lower
    are all at/above SMA200; short regime the mirror. Long entry
    ``crossover(close, lower)``; short entry ``crossover(close, upper)``. Long
    exit ``crossover(high, upper)`` or ``crossunder(close, sma300)``; short exit
    ``crossunder(low, lower)`` or ``crossover(close, sma250)``. SMA 250/300 are
    hardcoded in source. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbEmaSmaRegimeTouchFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = max(
            int(config.bb_length),
            int(config.trend_sma_length),
            int(config.long_exit_sma_length),
            int(config.short_exit_sma_length),
        )
        self._closes: deque[float] = deque(maxlen=window)
        self._ema = ExponentialMovingAverage(int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_sma250: float | None = None
        self._prev_sma300: float | None = None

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
        enter_long, enter_short, exit_long, exit_short = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pending = self._has_pending()

        # Pine order: entry long, close long, entry short, close short.
        if enter_long and not pending:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
            is_long = True
            is_short = False
        if exit_long and (is_long or self.portfolio.is_net_long(self.config.instrument_id)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if enter_short and not pending:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
            is_short = True
            is_long = False
        if exit_short and (is_short or self.portfolio.is_net_short(self.config.instrument_id)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _sma(self, length: int) -> float | None:
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        return sum(window) / length

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_sma250 = self._prev_sma250
        prev_sma300 = self._prev_sma300
        self._closes.append(close)
        self._ema.update_raw(close)
        bb_len = int(self.config.bb_length)
        sma200 = self._sma(int(self.config.trend_sma_length))
        sma250 = self._sma(int(self.config.short_exit_sma_length))
        sma300 = self._sma(int(self.config.long_exit_sma_length))
        ready = (
            self._ema.initialized
            and len(self._closes) >= bb_len
            and sma200 is not None
            and sma250 is not None
            and sma300 is not None
        )
        if not ready:
            return False, False, False, False
        bb_window = list(self._closes)[-bb_len:]
        basis = float(self._ema.value)
        mean = sum(bb_window) / bb_len
        dev = float(self.config.bb_mult) * sqrt(sum((x - mean) ** 2 for x in bb_window) / bb_len)
        upper = basis + dev
        lower = basis - dev
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_sma250 = sma250
        self._prev_sma300 = sma300
        if (
            prev_close is None
            or prev_high is None
            or prev_low is None
            or prev_upper is None
            or prev_lower is None
            or prev_sma250 is None
            or prev_sma300 is None
            or not trade
        ):
            return False, False, False, False
        long_trend = upper > sma200 and basis > sma200 and lower >= sma200
        short_trend = upper < sma200 and basis < sma200 and lower <= sma200
        enter_long = long_trend and _crossed_over(prev_close, prev_lower, close, lower)
        enter_short = short_trend and _crossed_over(prev_close, prev_upper, close, upper)
        exit_long = _crossed_over(prev_high, prev_upper, high, upper) or _crossed_under(
            prev_close, prev_sma300, close, sma300
        )
        exit_short = _crossed_under(prev_low, prev_lower, low, lower) or _crossed_over(
            prev_close, prev_sma250, close, sma250
        )
        return enter_long, enter_short, exit_long, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug='bb-ema-sma-regime-touch-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ema-sma-regime-touch-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_sma250 = None
        self._prev_sma300 = None

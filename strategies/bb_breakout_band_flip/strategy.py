from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _population_stdev(values: deque[float]) -> float:
    data = list(values)
    if not data:
        return 0.0
    mean = sum(data) / len(data)
    return sqrt(sum((value - mean) ** 2 for value in data) / len(data))


class BbBreakoutBandFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    ma_period: PositiveInt = 100
    warmup_days: PositiveInt = 120


class BbBreakoutBandFlip(Strategy):
    """Bollinger band close breakout flip; SMA100 is plot-only in Pine.

    FMZ index 5250 (自适应波段突破结合均线交叉量化策略系统-Adaptive-Bollinger-
    Breakout-with-Moving-Average-Quantitative-Strategy-System.md). Long when
    ``close > upperBB and close[1] <= upperBB[1]``; short on lower-band break.
    Opposite signal closes the other side before entry. Narrative mentions MA100
    filter but executable Pine does not use ``ma100`` in conditions. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; ``notional_fraction`` replaces
    ``strategy.equity / close`` sizing.
    Changelog 2026-08-20: logic review; band cross flip + population stdev OK.
    """

    def __init__(self, config: BbBreakoutBandFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = int(config.bb_length) + 2
        self._closes: deque[float] = deque(maxlen=cap)
        self._ma100 = SimpleMovingAverage(int(config.ma_period))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        if len(self._closes) < int(self.config.bb_length):
            return None
        window = list(self._closes)[-int(self.config.bb_length) :]
        basis = sum(window) / len(window)
        dev = float(self.config.bb_multiplier) * _population_stdev(deque(window))
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ma100.update_raw(close)
        bands = self._bands()
        long_sig = short_sig = False
        if trade and bands is not None:
            _, upper, lower = bands
            if (
                self._prev_close is not None
                and self._prev_upper is not None
                and self._prev_lower is not None
            ):
                long_sig = close > upper and self._prev_close <= self._prev_upper
                short_sig = close < lower and self._prev_close >= self._prev_lower
        if bands is not None:
            _, upper, lower = bands
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            emit_order_sizing_rejection(strategy_slug='bb-breakout-band-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-breakout-band-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ma100.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None

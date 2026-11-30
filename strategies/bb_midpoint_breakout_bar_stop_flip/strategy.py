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


class BbMidpointBreakoutBarStopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90


class BbMidpointBreakoutBarStopFlip(Strategy):
    """Candle-midpoint Bollinger breakout with entry-bar stop and opposite-candle TP.

    FMZ index 4492 (布林带突破结合均值回归的四小时级别量化交易策略-Bollinger-Breakout-
    with-Mean-Reversion-4H-Quantitative-Trading-Strategy.md).
    Pine: long when flat, ``close > open`` and ``(close+open)/2 > upperBand``;
    short when flat, ``close < open`` and ``(close+open)/2 < lowerBand``.
    Close long when ``close < upper and open < upper and close < open``;
    close short when ``close > lower and open > lower and close > open``.
    ``strategy.exit`` stop is the signal-bar low (long) / high (short); not refreshed.
    Title mentions 4H but executable ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Pine ``lev=3`` / ``qty=equity*lev/close`` replaced by ``order_fraction``.
    Changelog 2026-08-19: review — stop checks use bar low/high before entry bar.
    """

    def __init__(self, config: BbMidpointBreakoutBarStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._stop_price = 0.0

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
        bands = self._advance(bar, trade=True)
        if bands is None:
            return
        upper, lower = bands
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        mid = (close + open_) / 2.0
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        close_long = is_long and close < upper and open_ < upper and close < open_
        close_short = is_short and close > lower and open_ > lower and close > open_

        if is_long:
            hit_stop = self._stop_price > 0.0 and low <= self._stop_price
            if hit_stop or close_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_long = False
        elif is_short:
            hit_stop = self._stop_price > 0.0 and high >= self._stop_price
            if hit_stop or close_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_short = False

        is_flat = not is_long and not is_short
        open_long = is_flat and close > open_ and mid > upper
        open_short = is_flat and close < open_ and mid < lower

        if open_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            self._stop_price = low
        elif open_short and not self._has_pending():
            self._enter(OrderSide.SELL, close)
            self._stop_price = high

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        if not trade:
            return None
        return upper, lower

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

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-midpoint-breakout-bar-stop-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-midpoint-breakout-bar-stop-flip', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._stop_price = 0.0

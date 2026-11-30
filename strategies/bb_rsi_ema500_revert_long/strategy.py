from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot

ExitMethod = Literal["RSI", "Bollinger Bands"]


class BbRsiEma500RevertLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.8
    rsi_length: PositiveInt = 7
    rsi_overbought: PositiveFloat = 75.0
    rsi_oversold: PositiveFloat = 25.0
    rsi_exit_long: PositiveFloat = 75.0
    rsi_exit_short: PositiveFloat = 25.0
    ema_length: PositiveInt = 500
    enable_ema_filter: bool = True
    exit_method: ExitMethod = "RSI"
    allow_long: bool = True
    allow_short: bool = False
    enable_stop_loss: bool = True
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BbRsiEma500RevertLong(Strategy):
    """BB + RSI mean-reversion entries with optional EMA trend filter.

    FMZ index 4469 (布林带动量趋势跟踪量化策略-Bollinger-Bands-Momentum-Trend-
    Following-Quantitative-Strategy.md). Long when ``rsi < oversold`` and
    ``close < lower BB`` and (if enabled) ``close > ema``; short is the mirror
    but Pine default ``enableShort=false``. Exit method default ``RSI``
    (``rsi >= rsi_exit_long`` / ``rsi <= rsi_exit_short``); optional BB-band
    reverse close. Stop-loss input exists but Pine default is off. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. EMA length 500 will not initialize
    inside a 90-day daily window; that is honest Pine lookback, not shortened.
    """

    def __init__(self, config: BbRsiEma500RevertLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._entry_price = 0.0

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

        enter_long, enter_short, exit_long, exit_short = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._stop_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
        if is_short and self._stop_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False
        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
        if is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False

        if self._has_pending():
            return

        if enter_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        if enter_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

        if exit_long and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
        if exit_short and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0

    def _bands(self) -> tuple[float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.handle_bar(bar)
        self._ema.update_raw(close)
        bands = self._bands()
        ema_ready = (not self.config.enable_ema_filter) or self._ema.initialized
        if bands is None or not self._rsi.initialized or not ema_ready:
            return False, False, False, False
        upper, lower = bands
        rsi = float(self._rsi.value)
        ema_ok_long = True
        ema_ok_short = True
        if self.config.enable_ema_filter:
            ema = float(self._ema.value)
            ema_ok_long = close > ema
            ema_ok_short = close < ema
        enter_long = (
            self.config.allow_long
            and rsi < float(self.config.rsi_oversold)
            and close < lower
            and ema_ok_long
        )
        enter_short = (
            self.config.allow_short
            and rsi > float(self.config.rsi_overbought)
            and close > upper
            and ema_ok_short
        )
        if self.config.exit_method == "RSI":
            exit_long = rsi >= float(self.config.rsi_exit_long)
            exit_short = rsi <= float(self.config.rsi_exit_short)
        else:
            exit_long = close >= upper
            exit_short = close <= lower
        if not trade:
            return False, False, False, False
        return enter_long, enter_short, exit_long, exit_short

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        if not self.config.enable_stop_loss or self._entry_price <= 0.0:
            return False
        pct = float(self.config.stop_loss_pct) / 100.0
        if long:
            return low <= self._entry_price * (1.0 - pct)
        return high >= self._entry_price * (1.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        return True

    def _qty(self, price: float):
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
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-ema500-revert-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-ema500-revert-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._ema.reset()
        self._entry_price = 0.0

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbCandleAtrTrailLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    std_dev_mult: PositiveFloat = 1.5
    atr_multiplier: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 30


class BbCandleAtrTrailLong(Strategy):
    """Red-candle lower-band touch then green-candle long with ATR trailing exits.

    FMZ index 3327 (基于布林带和ATR的多级智能动态跟踪止损策略-Multi-Level-Intelligent-
    Dynamic-Trailing-Stop-Strategy-Based-on-Bollinger-Bands-and-ATR.md). Entry after a
    red bar touches the lower band followed by a green bar. Brackets: 20% profit target
    and 12% fixed stop from entry close; ATR trail activates after profit target or a
    green close at/above the upper band. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbCandleAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.length))
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._red_touched_lower = False
        self._target_price = 0.0
        self._stop_loss_price = 0.0
        self._trailing_stop_price = 0.0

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
        entry_signal = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._update_trailing(bar, close)
            if self._manage_exits(bar, close):
                return
        if not is_long and entry_signal:
            self._enter(close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.std_dev_mult) * sqrt(var)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, trade: bool) -> bool:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._atr.update_raw(high, low, close)
        bands = self._bands()
        entry_signal = False
        if bands is not None and self._atr.initialized:
            _, upper, lower = bands
            is_green = close > open_
            is_red = close < open_
            if close < lower and is_red:
                self._red_touched_lower = True
            if trade and self._red_touched_lower and is_green:
                entry_signal = True
                tp_ratio = float(self.config.take_profit_pct) / 100.0
                sl_ratio = float(self.config.stop_loss_pct) / 100.0
                self._target_price = close * (1.0 + tp_ratio)
                self._stop_loss_price = close * (1.0 - sl_ratio)
                self._trailing_stop_price = 0.0
                self._red_touched_lower = False
        return entry_signal

    def _update_trailing(self, bar: Bar, close: float) -> None:
        bands = self._bands()
        if bands is None or not self._atr.initialized:
            return
        _, upper, _ = bands
        is_green = close > bar.open.as_double()
        atr = float(self._atr.value) * float(self.config.atr_multiplier)
        if self._target_price > 0.0 and close >= self._target_price:
            if self._trailing_stop_price <= 0.0:
                self._trailing_stop_price = close - atr
            else:
                self._trailing_stop_price = max(self._trailing_stop_price, close - atr)
        if close >= upper and is_green:
            if self._trailing_stop_price <= 0.0:
                self._trailing_stop_price = close - atr
            else:
                self._trailing_stop_price = max(self._trailing_stop_price, close - atr)

    def _manage_exits(self, bar: Bar, close: float) -> bool:
        if self._trailing_stop_price > 0.0 and close < self._trailing_stop_price:
            self._reset_trade_state()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._stop_loss_price > 0.0 and close <= self._stop_loss_price:
            self._reset_trade_state()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def _reset_trade_state(self) -> None:
        self._target_price = 0.0
        self._stop_loss_price = 0.0
        self._trailing_stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
            emit_order_sizing_rejection(strategy_slug='bb-candle-atr-trail-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-candle-atr-trail-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._closes.clear()
        self._red_touched_lower = False
        self._reset_trade_state()

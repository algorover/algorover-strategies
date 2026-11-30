from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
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


class _PineCci:
    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.initialized = False

    def update(self, src: float) -> None:
        self._values.append(src)
        if len(self._values) < self._length:
            return
        window = list(self._values)
        mean = sum(window) / self._length
        mad = sum(abs(x - mean) for x in window) / self._length
        if mad == 0.0:
            self.value = 0.0
        else:
            self.value = (src - mean) / (0.015 * mad)
        self.initialized = True

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0
        self.initialized = False


class BbCciMaCrossAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 50
    cci_turbo_length: PositiveInt = 6
    cci_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    take_profit_atr_mult: PositiveFloat = 2.0
    stop_loss_atr_mult: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BbCciMaCrossAtrBracketFlip(Strategy):
    """SMA cross with dual CCI filter and ATR brackets.

    FMZ index 4822 (波林带结合伍迪CCI多重指标过滤交易信号策略-Multi-Indicator-Filtered-Trading-Strategy-with-Bollinger-Bands-and-Woodies-CCI.md).
    Executable Pine uses ``crossover(close, ma_short)`` / ``crossunder`` gated by
    CCI(6) and CCI(14) sharing sign; ATR bracket with 2×ATR take-profit and 1×ATR
    stop. Plotted Bollinger/OBV bands are omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbCciMaCrossAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._cci_turbo = _PineCci(int(config.cci_turbo_length))
        self._cci = _PineCci(int(config.cci_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and self._bracket_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif is_short and self._bracket_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending() or not self._atr.initialized:
            return
        atr = float(self._atr.value)
        if state["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = close - atr * float(self.config.stop_loss_atr_mult)
            self._take_profit_price = close + atr * float(self.config.take_profit_atr_mult)
        elif state["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = close + atr * float(self.config.stop_loss_atr_mult)
            self._take_profit_price = close - atr * float(self.config.take_profit_atr_mult)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ma = self._prev_ma
        self._ma.update_raw(close)
        self._cci_turbo.update(close)
        self._cci.update(close)
        self._atr.handle_bar(bar)
        if not self._ma.initialized or not self._cci_turbo.initialized or not self._cci.initialized:
            if self._ma.initialized:
                self._prev_ma = float(self._ma.value)
            self._prev_close = close
            return None
        ma = float(self._ma.value)
        long_sig = short_sig = False
        if trade and prev_close is not None and prev_ma is not None:
            cci_buy = self._cci_turbo.value > 0.0 and self._cci.value > 0.0
            cci_sell = self._cci_turbo.value < 0.0 and self._cci.value < 0.0
            long_sig = _crossed_over(prev_close, prev_ma, close, ma) and cci_buy
            short_sig = _crossed_under(prev_close, prev_ma, close, ma) and cci_sell
        self._prev_close = close
        self._prev_ma = ma
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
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
            emit_order_sizing_rejection(strategy_slug='bb-cci-ma-cross-atr-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-cci-ma-cross-atr-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ma.reset()
        self._cci_turbo.reset()
        self._cci.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_ma = None
        self._clear_brackets()

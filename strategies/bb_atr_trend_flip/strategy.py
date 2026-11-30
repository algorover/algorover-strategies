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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbAtrTrendFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    atr_period: PositiveInt = 10
    atr_sensitivity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 45


class BbAtrTrendFlip(Strategy):
    """Bollinger band breaks plus ATR trailing-stop entries; SMA basis exits.

    FMZ index 4438 (Bollinger-Band-ATR-Trend-Following-Strategy.md). Long on
    cross below lower band or cross up through ATR trail; short on cross above
    upper band or cross down through ATR trail. Close long when close > basis;
    close short when close < basis.     Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    Review 2026-08-19: ATR entries cross prior bar's trailing stop, not the updated stop.
    """

    def __init__(self, config: BbAtrTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        cap = int(config.bb_length) + int(config.atr_period) + 5
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=cap)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_atr_stop: float | None = None
        self._atr_stop: float | None = None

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
        if signals is None or self._has_pending():
            return

        close = signals["close"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and signals["close_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if is_short and signals["close_short"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if signals["long_entry"]:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif signals["short_entry"]:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        length = int(self.config.bb_length)
        atr_period = int(self.config.atr_period)
        if len(self._closes) < max(length, atr_period + 1):
            return None

        closes = list(self._closes)
        basis = sum(closes[-length:]) / length
        variance = sum((x - basis) ** 2 for x in closes[-length:]) / length
        stdev = variance**0.5
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev

        atr_sum = 0.0
        for i in range(atr_period):
            atr_sum += abs(closes[-1 - i] - closes[-2 - i])
        atr_value = atr_sum / atr_period
        loss = float(self.config.atr_sensitivity)

        prev_stop = self._atr_stop if self._atr_stop is not None else close
        if close > prev_stop:
            atr_stop = max(prev_stop, close - loss * atr_value)
        elif close < prev_stop:
            atr_stop = min(prev_stop, close + loss * atr_value)
        else:
            atr_stop = close - loss * atr_value

        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_atr_stop = self._prev_atr_stop

        long_entry = short_entry = close_long = close_short = False
        if trade and prev_close is not None and prev_lower is not None and prev_upper is not None:
            long_bb = _crossed_under(prev_close, prev_lower, close, lower)
            short_bb = _crossed_over(prev_close, prev_upper, close, upper)
            close_long = close > basis
            close_short = close < basis
            buy_atr = (
                prev_atr_stop is not None
                and prev_close <= prev_atr_stop
                and close > prev_atr_stop
            )
            sell_atr = (
                prev_atr_stop is not None
                and prev_close >= prev_atr_stop
                and close < prev_atr_stop
            )
            long_entry = long_bb or buy_atr
            short_entry = short_bb or sell_atr

        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper
        self._prev_atr_stop = atr_stop
        self._atr_stop = atr_stop

        if not trade:
            return None
        return {
            "close": close,
            "long_entry": long_entry,
            "short_entry": short_entry,
            "close_long": close_long,
            "close_short": close_short,
        }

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
            emit_order_sizing_rejection(strategy_slug='bb-atr-trend-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-atr-trend-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._prev_atr_stop = None
        self._atr_stop = None

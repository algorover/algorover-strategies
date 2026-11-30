from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _RollingExtreme:
    def __init__(self, length: int, *, highest: bool) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._highest = highest
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = max(self._values) if self._highest else min(self._values)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class AtrChandelierRsiBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 8
    atr_multiplier: PositiveFloat = 3.0
    rsi_length: PositiveInt = 11
    rsi_oversold: PositiveFloat = 20.0
    rsi_overbought: PositiveFloat = 80.0
    stop_loss_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30


class AtrChandelierRsiBracket(Strategy):
    """Chandelier breakout with RSI filter and ATR bracket exits.

    FMZ index 3385 — ATR-Chandelier-Exit-Strategy-with-Relative-Strength-Index.md.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``. Long on ``crossover(close,
    highest(high,n)-atr*mult)`` when ``rsi < oversold``; short on symmetric cross
    under lowest band when ``rsi > overbought``. Bracket stop/limit set from entry
    close ± ATR multiples (``ta.atr`` Wilder). Same-bar bracket checks use bar
    high/low vs fixed entry levels.

    Changelog 2026-08-14: initial port.
    """

    def __init__(self, config: AtrChandelierRsiBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.atr_length)
        self._atr = AverageTrueRange(length, ma_type=MovingAverageType.WILDER)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._high_roll = _RollingExtreme(length, highest=True)
        self._low_roll = _RollingExtreme(length, highest=False)
        self._prev_close: float | None = None
        self._prev_ch_long: float | None = None
        self._prev_ch_short: float | None = None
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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if is_long:
                stop_hit = self._stop_price > 0.0 and low <= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            else:
                stop_hit = self._stop_price > 0.0 and high >= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if stop_hit or tp_hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = is_short = False
                self._stop_price = self._take_profit_price = 0.0

        if self._has_pending():
            return

        atr = self._atr.value
        if self.config.allow_long and long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = close - float(self.config.stop_loss_atr_mult) * atr
            self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr
        elif self.config.allow_short and short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = close + float(self.config.stop_loss_atr_mult) * atr
            self._take_profit_price = close - float(self.config.take_profit_atr_mult) * atr

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        self._rsi.update_raw(close)
        ch_high = self._high_roll.update(high)
        ch_low = self._low_roll.update(low)
        if (
            not self._atr.initialized
            or not self._rsi.initialized
            or ch_high is None
            or ch_low is None
            or self._prev_close is None
            or self._prev_ch_long is None
            or self._prev_ch_short is None
        ):
            if ch_high is not None and ch_low is not None and self._atr.initialized:
                self._prev_ch_long = ch_high - float(self.config.atr_multiplier) * self._atr.value
                self._prev_ch_short = ch_low + float(self.config.atr_multiplier) * self._atr.value
            self._prev_close = close
            return None

        ch_long = ch_high - float(self.config.atr_multiplier) * self._atr.value
        ch_short = ch_low + float(self.config.atr_multiplier) * self._atr.value
        long_sig = (
            crossed_over(self._prev_close, self._prev_ch_long, close, ch_long)
            and self._rsi.value < float(self.config.rsi_oversold)
        )
        short_sig = (
            crossed_under(self._prev_close, self._prev_ch_short, close, ch_short)
            and self._rsi.value > float(self.config.rsi_overbought)
        )
        self._prev_close = close
        self._prev_ch_long = ch_long
        self._prev_ch_short = ch_short
        if not trade:
            return None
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
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-chandelier-rsi-bracket", error=exc, instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-chandelier-rsi-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._rsi.reset()
        self._high_roll.reset()
        self._low_roll.reset()
        self._prev_close = self._prev_ch_long = self._prev_ch_short = None
        self._stop_price = self._take_profit_price = 0.0

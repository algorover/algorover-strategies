from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class _MacdCross:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = fast
        self._slow = slow
        self._signal = signal
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False

    def update(self, close: float) -> tuple[bool, bool]:
        self._prev_macd = (
            self._fast_ema - self._slow_ema
            if self._fast_ema is not None and self._slow_ema is not None
            else self._prev_macd
        )
        self._prev_signal = self._signal_ema if self._signal_ema is not None else self._prev_signal
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow)
        macd_line = self._fast_ema - self._slow_ema
        self._signal_ema = _ema_next(self._signal_ema, macd_line, self._signal)
        self.initialized = self._signal_ema is not None
        cross_up = _crossed_over(self._prev_macd, self._prev_signal, macd_line, self._signal_ema)
        cross_down = _crossed_under(self._prev_macd, self._prev_signal, macd_line, self._signal_ema)
        return cross_up, cross_down

    def reset(self) -> None:
        self._fast_ema = None
        self._slow_ema = None
        self._signal_ema = None
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False


class BbRsiMacdBandIntervalFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 42
    rsi_buy_level: PositiveFloat = 45.0
    rsi_sell_level: PositiveFloat = 55.0
    bb_length: PositiveInt = 60
    bb_mult: PositiveFloat = 2.0
    macd_fast: PositiveInt = 36
    macd_slow: PositiveInt = 78
    macd_signal: PositiveInt = 27
    min_bars_between_trades: PositiveInt = 45
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30


class BbRsiMacdBandIntervalFlip(Strategy):
    """BB + RSI + MACD triple confirm with trade interval gating.

    FMZ index 5179 (结合布林带与RSI的自适应震荡趋势交易策略).
    Pine long when RSI<45, close below lower BB (×1.02), MACD cross up; short
    mirrors with RSI>55, upper BB (×0.98), MACD cross down. Alternating
    ``last_signal_buy`` plus ``min_bars_between_trades`` spacing. Source
    ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); bar-count
    lengths scaled ×3 (14→42, 20→60, MACD 12/26/9→36/78/27, interval 15→45).
    """

    def __init__(self, config: BbRsiMacdBandIntervalFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_buy_level >= config.rsi_sell_level:
            raise ValueError("rsi_buy_level must be below rsi_sell_level")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdCross(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._last_signal_buy: bool | None = None
        self._last_trade_bar: int | None = None
        self._bar_index = -1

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
        if self._real_loss_exit(bar.close.as_double()):
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        can_buy, can_sell = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if can_buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
            self._last_signal_buy = True
            self._last_trade_bar = self._bar_index
        elif can_sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)
            self._last_signal_buy = False
            self._last_trade_bar = self._bar_index

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        self._bar_index += 1
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        macd_up, macd_down = self._macd.update(close)

        if not (self._rsi.initialized and self._macd.initialized and len(self._closes) >= int(self.config.bb_length)):
            return None

        basis = sum(self._closes) / len(self._closes)
        variance = sum((x - basis) ** 2 for x in self._closes) / len(self._closes)
        dev = sqrt(variance) * float(self.config.bb_mult)
        lower_band = basis - dev
        upper_band = basis + dev
        rsi = self._rsi.value

        buy_signal = (
            rsi < float(self.config.rsi_buy_level)
            and close < lower_band * 1.02
            and macd_up
        )
        sell_signal = (
            rsi > float(self.config.rsi_sell_level)
            and close > upper_band * 0.98
            and macd_down
        )

        if not trade:
            return None

        time_elapsed = (
            self._last_trade_bar is None
            or (self._bar_index - self._last_trade_bar) >= int(self.config.min_bars_between_trades)
        )
        can_buy = buy_signal and (self._last_signal_buy is None or not self._last_signal_buy) and time_elapsed
        can_sell = sell_signal and (self._last_signal_buy is True) and time_elapsed
        return can_buy, can_sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-macd-band-interval-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-macd-band-interval-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.portfolio.is_net_short(self.config.instrument_id) and close >= average * (
            1.0 + float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._macd.reset()
        self._last_signal_buy = None
        self._last_trade_bar = None
        self._bar_index = -1

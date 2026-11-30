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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class BbDualBandRsiMacdFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 34
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_long_level: PositiveFloat = 70.0
    rsi_short_level: PositiveFloat = 30.0
    macd_length_constant: PositiveFloat = 9.0
    warmup_days: PositiveInt = 90


class BbDualBandRsiMacdFlip(Strategy):
    """Dual-band Bollinger breakout with RSI and literal Pine MACD constant cross.

    FMZ index 3943 (Multi-Indicator-Bollinger-Bands-Trading-Strategy.md). Uses the
    final MACD block: long when close crosses upper 1σ band, RSI above 70, and
    ``ta.crossover(close, macdLength)`` with default ``macdLength=9``; short is symmetric.
    Exits on basis cross, RSI extremes, or close crossing the constant 9 level.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbDualBandRsiMacdFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd_const = float(config.macd_length_constant)
        self._prev_close: float | None = None
        self._prev_upper1 = 0.0
        self._prev_lower1 = 0.0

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
        buy_sig, sell_sig, exit_long, exit_short = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if exit_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
        if self._has_pending():
            return
        if buy_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif sell_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        dev = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        upper1 = basis + dev
        lower1 = basis - dev
        return basis, upper1, lower1

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        if not self._rsi.initialized:
            self._prev_close = close
            return None
        bands = self._bands()
        if bands is None:
            self._prev_close = close
            return None
        basis, upper1, lower1 = bands
        rsi_val = self._rsi.value
        prev_close = self._prev_close
        const = self._macd_const
        buy_sig = sell_sig = exit_long = exit_short = False
        if trade and prev_close is not None:
            long_entry = _crossed_over(prev_close, self._prev_upper1, close, upper1)
            short_entry = _crossed_under(prev_close, self._prev_lower1, close, lower1)
            rsi_long = rsi_val > float(self.config.rsi_long_level)
            rsi_short = rsi_val < float(self.config.rsi_short_level)
            macd_long = _crossed_over(prev_close, const, close, const)
            macd_short = _crossed_under(prev_close, const, close, const)
            buy_sig = long_entry and rsi_long and macd_long
            sell_sig = short_entry and rsi_short and macd_short
            exit_long = macd_short or rsi_short or close < basis
            exit_short = macd_long or rsi_long or close > basis
        self._prev_close = close
        self._prev_upper1 = upper1
        self._prev_lower1 = lower1
        if not trade:
            return False, False, False, False
        return buy_sig, sell_sig, exit_long, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug='bb-dual-band-rsi-macd-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-dual-band-rsi-macd-flip', instrument_id=str(self.config.instrument_id),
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

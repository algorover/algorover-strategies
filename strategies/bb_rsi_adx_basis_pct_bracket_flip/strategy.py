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


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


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


class BbRsiAdxBasisPctBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 60
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 20
    rsi_oversold: PositiveFloat = 35.0
    rsi_overbought: PositiveFloat = 65.0
    adx_max_entry: PositiveFloat = 32.0
    adx_di_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    stop_pct: PositiveFloat = 0.009
    take_profit_pct: PositiveFloat = 0.009
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class BbRsiAdxBasisPctBracketFlip(Strategy):
    """BB RSI cross with low ADX and basis reversion exits.

    FMZ index 5798 (黄金布林带跳空回归系统Golden-Bollinger-Band-Gap-Reversion-System.md).
    Executable Pine: long when ``close < upper`` and ``crossover(rsi, oversold)`` and
    ``adx < 32``; short when ``close > upper`` and ``crossunder(rsi, overbought)``;
    basis cross closes; Pine ``profit=90/loss=90`` forex ticks mapped to ``0.009`` pct.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    2026-08-21 review: always run ``_advance`` before pending gate; pending only blocks entries.
    """

    def __init__(self, config: BbRsiAdxBasisPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._adx_prev_high: float | None = None
        self._adx_prev_low: float | None = None
        self._adx_prev_close: float | None = None
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._entry_price = 0.0
        self._entry_side: OrderSide | None = None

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

        enter_long, enter_short, exit_long, exit_short, exit_bracket_long, exit_bracket_short = (
            self._advance(bar, trade=True)
        )
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if (exit_long or exit_bracket_long) and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
            self._entry_side = None
            is_long = False
        elif (exit_short or exit_bracket_short) and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
            self._entry_side = None
            is_short = False

        if self._has_pending():
            return

        close = bar.close.as_double()
        if enter_long and self.config.allow_long and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close
                self._entry_side = OrderSide.BUY
        elif enter_short and self.config.allow_short and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if self._enter(OrderSide.SELL, close):
                self._entry_price = close
                self._entry_side = OrderSide.SELL

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _adx(self, high: float, low: float, close: float) -> float | None:
        di_len = int(self.config.adx_di_length)
        adx_len = int(self.config.adx_smooth)
        if (
            self._adx_prev_high is None
            or self._adx_prev_low is None
            or self._adx_prev_close is None
        ):
            self._adx_prev_high = high
            self._adx_prev_low = low
            self._adx_prev_close = close
            return None
        up_move = high - self._adx_prev_high
        down_move = self._adx_prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        tr = max(
            high - low,
            abs(high - self._adx_prev_close),
            abs(low - self._adx_prev_close),
        )
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, di_len)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, di_len)
        self._tr_rma = _rma_step(self._tr_rma, tr, di_len)
        self._adx_prev_high = high
        self._adx_prev_low = low
        self._adx_prev_close = close
        if self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus - minus) / denom
        self._adx_rma = _rma_step(self._adx_rma, dx, adx_len)
        return self._adx_rma

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_rsi = self._prev_rsi

        self._closes.append(close)
        self._rsi.update(close)
        adx = self._adx(high, low, close)
        bands = self._bands()

        enter_long = enter_short = exit_long = exit_short = False
        exit_bracket_long = exit_bracket_short = False

        if bands is not None and self._rsi.initialized and adx is not None:
            basis, upper, _lower = bands
            rsi_val = self._rsi.value
            if trade and prev_close is not None and prev_rsi is not None:
                rsi_cross_up = prev_rsi <= float(self.config.rsi_oversold) and rsi_val > float(
                    self.config.rsi_oversold
                )
                rsi_cross_dn = prev_rsi >= float(self.config.rsi_overbought) and rsi_val < float(
                    self.config.rsi_overbought
                )
                enter_long = (
                    self.config.allow_long
                    and close < upper
                    and rsi_cross_up
                    and adx < float(self.config.adx_max_entry)
                )
                enter_short = (
                    self.config.allow_short
                    and close > upper
                    and rsi_cross_dn
                    and adx < float(self.config.adx_max_entry)
                )
                if self.portfolio.is_net_long(self.config.instrument_id):
                    exit_long = prev_close >= basis and close < basis
                if self.portfolio.is_net_short(self.config.instrument_id):
                    exit_short = prev_close <= basis and close > basis
                entry_price = self._average_entry_price()
                if entry_price is not None and self._entry_side is not None:
                    if self._entry_side == OrderSide.BUY:
                        stop = entry_price * (1.0 - float(self.config.stop_pct))
                        target = entry_price * (1.0 + float(self.config.take_profit_pct))
                        exit_bracket_long = close <= stop or close >= target
                    else:
                        stop = entry_price * (1.0 + float(self.config.stop_pct))
                        target = entry_price * (1.0 - float(self.config.take_profit_pct))
                        exit_bracket_short = close >= stop or close <= target

        self._prev_close = close
        if self._rsi.initialized:
            self._prev_rsi = self._rsi.value
        return enter_long, enter_short, exit_long, exit_short, exit_bracket_long, exit_bracket_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry_price(self) -> float | None:
        positions = (
            self.cache.positions_open(instrument_id=self.config.instrument_id)
            if self.cache is not None
            else []
        )
        if positions:
            self._entry_price = float(positions[0].avg_px_open)
        return self._entry_price if self._entry_price > 0.0 else None

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return True
        return False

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
                strategy_slug="bb-rsi-adx-basis-pct-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-adx-basis-pct-bracket-flip",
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
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._adx_rma = None
        self._adx_prev_high = None
        self._adx_prev_low = None
        self._adx_prev_close = None
        self._prev_close = None
        self._prev_rsi = None
        self._entry_price = 0.0
        self._entry_side = None

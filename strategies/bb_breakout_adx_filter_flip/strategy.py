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


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbBreakoutAdxFilterFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    adx_di_length: PositiveInt = 20
    adx_length: PositiveInt = 14
    adx_level: PositiveFloat = 30.0
    adx_close_enabled: bool = True
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90


class BbBreakoutAdxFilterFlip(Strategy):
    """Bollinger breakout entries gated by low ADX; close all when ADX rises.

    FMZ index 4126 (Dual-Breakout-Strategy.md). Long on ``crossover(close, lower)``
    with ADX below threshold; short on ``crossunder(close, upper)``; ``close_all``
    when ADX exceeds threshold (default on). Swing SL/TP omitted (Pine default off).
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-18: review — ``trade_reverse`` maps BUY→short and SELL→long;
    entry guards target side (not ``not is_long``) so reverse mode flips correctly.
    """

    def __init__(self, config: BbBreakoutAdxFilterFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = int(config.bb_length) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_close_sig: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None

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

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if signals["adx_close"] and (is_long or is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if signals["buy"]:
            self._flip_to(self._entry_side("buy"), close, trade_id)
        elif signals["sell"]:
            self._flip_to(self._entry_side("sell"), close, trade_id)

    def _entry_side(self, signal: str) -> OrderSide:
        if signal == "buy":
            return OrderSide.SELL if self.config.trade_reverse else OrderSide.BUY
        return OrderSide.BUY if self.config.trade_reverse else OrderSide.SELL

    def _flip_to(self, side: OrderSide, price: float, trade_id: InstrumentId) -> None:
        if side == OrderSide.BUY and self.portfolio.is_net_long(trade_id):
            return
        if side == OrderSide.SELL and self.portfolio.is_net_short(trade_id):
            return
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            self.close_all_positions(trade_id, reduce_only=True)
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close_sig = self._prev_close_sig
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper

        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None

        closes = list(self._closes)
        basis = sum(closes[-bb_len:]) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len)
        upper = basis + float(self.config.bb_multiplier) * dev
        lower = basis - float(self.config.bb_multiplier) * dev
        adx_val = self._update_adx(high, low, close)
        if adx_val is None or prev_close_sig is None:
            self._prev_close_sig = close
            self._prev_lower = lower
            self._prev_upper = upper
            return None

        buy = (
            prev_lower is not None
            and crossed_over(prev_close_sig, prev_lower, close, lower)
            and adx_val < float(self.config.adx_level)
        )
        sell = (
            prev_upper is not None
            and crossed_under(prev_close_sig, prev_upper, close, upper)
            and adx_val < float(self.config.adx_level)
        )
        adx_close = (
            self.config.adx_close_enabled and adx_val > float(self.config.adx_level)
        )

        self._prev_close_sig = close
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return {"buy": buy, "sell": sell, "adx_close": adx_close}

    def _update_adx(self, high: float, low: float, close: float) -> float | None:
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if prev_high is None or prev_low is None or prev_close is None:
            return None

        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        di_len = int(self.config.adx_di_length)
        adx_len = int(self.config.adx_length)
        self._tr_rma = _rma_step(self._tr_rma, tr, di_len)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, di_len)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, di_len)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._adx_rma = _rma_step(self._adx_rma, dx, adx_len)
        return self._adx_rma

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
            emit_order_sizing_rejection(strategy_slug='bb-breakout-adx-filter-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-breakout-adx-filter-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._adx_rma = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_close_sig = None
        self._prev_lower = None
        self._prev_upper = None

from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def _crossed_over(previous: float, previous_anchor: float, value: float, anchor: float) -> bool:
    return previous <= previous_anchor and value > anchor


def _crossed_under(previous: float, previous_anchor: float, value: float, anchor: float) -> bool:
    return previous >= previous_anchor and value < anchor


def _signals(
    previous_21: float,
    previous_55: float,
    ema13: float,
    ema21: float,
    ema55: float,
) -> tuple[bool, bool]:
    """Return the Pine-compatible long and short signals for one closed bar.

    The source uses EMA8 as a numeric truth value, which is true for positive
    prices, so EMA8 does not impose an ordering condition on the signal.
    """
    long_signal = _crossed_over(previous_21, previous_55, ema21, ema55) and ema13 > ema55
    short_signal = _crossed_under(previous_21, previous_55, ema21, ema55) and ema13 < ema55
    return long_signal, short_signal


class CmMultipleEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema8_period: PositiveInt = 8
    ema13_period: PositiveInt = 13
    ema21_period: PositiveInt = 21
    ema55_period: PositiveInt = 55
    warmup_days: PositiveInt = 14


class CmMultipleEmaCrossover(Strategy):
    """Trade EMA21/EMA55 crosses with the source EMA13 side condition.

    FMZ strategy 427460 evaluates completed 6-hour bars. Opposite signals
    reverse the current position. The source defines no stop loss or take
    profit, so positions remain open until the next opposite signal.
    """

    def __init__(self, config: CmMultipleEmaCrossoverConfig) -> None:
        super().__init__(config)
        if not (
            config.ema8_period < config.ema13_period
            < config.ema21_period
            < config.ema55_period
        ):
            raise ValueError("EMA periods must satisfy ema8 < ema13 < ema21 < ema55")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema8 = ExponentialMovingAverage(config.ema8_period)
        self._ema13 = ExponentialMovingAverage(config.ema13_period)
        self._ema21 = ExponentialMovingAverage(config.ema21_period)
        self._ema55 = ExponentialMovingAverage(config.ema55_period)
        self._previous_21: float | None = None
        self._previous_55: float | None = None
        self._pending_reversal: OrderSide | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_21 = self._previous_21
        previous_55 = self._previous_55
        ema13, ema21, ema55, ready = self._update(bar)
        if not ready or previous_21 is None or previous_55 is None:
            return

        long_signal, short_signal = _signals(
            previous_21,
            previous_55,
            ema13,
            ema21,
            ema55,
        )
        if long_signal:
            self._pending_reversal = OrderSide.BUY
        elif short_signal:
            self._pending_reversal = OrderSide.SELL
        target = self._pending_reversal
        if target is None or self._has_pending(target):
            return
        self._reverse_to(target, bar.close.as_double())

    def _update(self, bar: Bar) -> tuple[float, float, float, bool]:
        """Update all EMAs and return EMA13, EMA21, EMA55, and readiness."""
        close = bar.close.as_double()
        self._ema8.update_raw(close)
        self._ema13.update_raw(close)
        self._ema21.update_raw(close)
        self._ema55.update_raw(close)
        if not all(
            indicator.initialized
            for indicator in (self._ema8, self._ema13, self._ema21, self._ema55)
        ):
            return 0.0, 0.0, 0.0, False
        ema13 = float(self._ema13.value)
        ema21 = float(self._ema21.value)
        ema55 = float(self._ema55.value)
        self._previous_21 = ema21
        self._previous_55 = ema55
        return ema13, ema21, ema55, True

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            self._pending_reversal = None
            return
        if is_long or is_short:
            # 反手分两步：只提交减仓单，下一根 bar 确认空仓及无在途单后才开新方向。
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
        # 确定性 sizing 拒绝不按旧信号逐 bar 重试；只由新的交叉信号重新触发。
        self._pending_reversal = None

    def _quantity(self, price: float):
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
            emit_order_sizing_rejection(strategy_slug="cm-multiple-ema-crossover", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="cm-multiple-ema-crossover", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional,
            "quantity": quantity.as_double(),
            "actual_notional": minimums.actual_notional,
        })
        return quantity

    def _has_pending(self, target: OrderSide) -> bool:
        """撤销与最新反手目标冲突的开仓单，等待真实撤单回报。"""
        instrument_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        opposite = (target == OrderSide.BUY and self.portfolio.is_net_short(instrument_id)) or (
            target == OrderSide.SELL and self.portfolio.is_net_long(instrument_id)
        )
        for order in pending:
            if order.is_reduce_only:
                continue
            if (order.side != target or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema8.reset()
        self._ema13.reset()
        self._ema21.reset()
        self._ema55.reset()
        self._previous_21 = None
        self._previous_55 = None
        self._pending_reversal = None

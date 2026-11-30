from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class CoralDonchianConfirmFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_length: PositiveInt = 20
    coral_period: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class CoralDonchianConfirmFlip(Strategy):
    """Dual Coral Trend and Donchian confirmation with state-machine flip entries.

    FMZ index 5266 (自适应趋势跟踪与多重确认交易策略Adaptive-Trend-Following-and-Multi-Confirmation-Trading-Strategy.md).
    Enter long when both Coral and Donchian trends turn bullish and trendState != 1;
    enter short on dual bearish when trendState != -1. No Pine exit beyond flip.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-20: Donchian breakout uses prior-bar ``hh[1]``/``ll[1]`` saved after each roll.
    """

    def __init__(self, config: CoralDonchianConfirmFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._coral_ema = ExponentialMovingAverage(int(config.coral_period))
        self._highs: deque[float] = deque(maxlen=int(config.donchian_length))
        self._lows: deque[float] = deque(maxlen=int(config.donchian_length))
        self._coral_trend = 0
        self._donchian_trend = 0
        self._trend_state = 0
        self._prev_hh: float | None = None
        self._prev_ll: float | None = None

    # 单根反手目标仅在旧仓真实平掉前保留，提交新开仓后立即清除。
    _pending_target = 0
    _closing_for_reversal = False
    _blocked_signal = 0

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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        desired = 1 if buy_sig else -1 if sell_sig else 0
        if desired == 0:
            self._blocked_signal = 0
        elif desired != self._blocked_signal:
            # 后来的反向目标覆盖旧目标；相同 sizing 拒绝不逐根重试。
            self._pending_target = desired
            self._blocked_signal = 0
        if self._pending_target:
            self._rebalance(self._pending_target, bar.close.as_double())

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        """先撤旧开仓、reduce-only 平旧仓，确认 flat 后才提交新目标。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if (order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)) and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._closing_for_reversal:
                # 新信号回到原方向时，只取消反手平仓，不取消保护平仓。
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._closing_for_reversal = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            if not self._closing_for_reversal:
                self._closing_for_reversal = True
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._closing_for_reversal = False
        self._pending_target = 0
        if not self._enter(side, price):
            self._blocked_signal = desired
            return
        # 真实交易所拒绝/取消后，同一连续信号也不得逐 bar 重投。
        self._blocked_signal = desired

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        smooth = (high + low + close) / 3.0
        self._coral_ema.update_raw(smooth)
        prev_hh = self._prev_hh
        prev_ll = self._prev_ll

        if self._coral_ema.initialized:
            coral = float(self._coral_ema.value)
            if close > coral:
                self._coral_trend = 1
            elif close < coral:
                self._coral_trend = -1
        if prev_hh is not None and prev_ll is not None:
            if close > prev_hh:
                self._donchian_trend = 1
            elif close < prev_ll:
                self._donchian_trend = -1

        buy_sig = sell_sig = False
        if trade and self._coral_ema.initialized and prev_hh is not None:
            if (
                self._coral_trend == 1
                and self._donchian_trend == 1
                and self._trend_state != 1
            ):
                buy_sig = True
                self._trend_state = 1
            elif (
                self._coral_trend == -1
                and self._donchian_trend == -1
                and self._trend_state != -1
            ):
                sell_sig = True
                self._trend_state = -1

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) >= int(self.config.donchian_length):
            self._prev_hh = max(self._highs)
            self._prev_ll = min(self._lows)
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

        return True

    def _qty(self, price: float):
        """按 Runtime 当前权益、已成交及未成交开仓敞口裁剪订单。"""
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
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="coral-donchian-confirm-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="coral-donchian-confirm-flip", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pending_target = 0
        self._closing_for_reversal = False
        self._blocked_signal = 0
        self._coral_ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._coral_trend = 0
        self._donchian_trend = 0
        self._trend_state = 0
        self._prev_hh = None
        self._prev_ll = None

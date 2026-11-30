from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class CoordinateSlidingStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_k: PositiveInt = 1
    smooth_d: PositiveInt = 7
    rsi_length: PositiveInt = 5
    stoch_length: PositiveInt = 7
    roc_length: PositiveInt = 14
    percent_change: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 9.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class CoordinateSlidingStopLoss(Strategy):
    """Trade Stochastic RSI direction when smoothed ROC shows active movement.

    This is a bar-based port of FMZ strategy 430880. The source evaluates two-hour
    bars, reverses when the Stochastic RSI direction changes during active movement,
    and places fixed percentage stop-loss and take-profit levels from entry. Although
    the source title mentions a sliding stop, its executable exit uses the position
    average price and never applies the separately calculated high and low trackers.
    """

    def __init__(self, config: CoordinateSlidingStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_source: float | None = None
        self._gains: deque[float] = deque(maxlen=int(config.rsi_length))
        self._losses: deque[float] = deque(maxlen=int(config.rsi_length))
        self._rsi_values: deque[float] = deque(maxlen=int(config.stoch_length))
        self._raw_stoch_values: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_values: deque[float] = deque(maxlen=int(config.smooth_d))
        self._closes: deque[float] = deque(maxlen=int(config.roc_length) + 1)
        self._roc_seed: deque[float] = deque(maxlen=self._roc_ema_length)
        self._ema_roc: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_target = 0
        self._blocked_signal = 0
        self._closing_for_reversal = False
        self._protective_closing = False
        self._protective_close_sent = False

    @property
    def _roc_ema_length(self) -> int:
        return max(1, int(self.config.roc_length) // 2)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high, low, close = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        long_signal, short_signal = self._advance(close)
        if self._protective_closing:
            self._drive_protective_close()
            return
        if (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long):
            self._pending_target = 0
            self._protective_closing = True
            self._protective_close_sent = False
            self._drive_protective_close()
            self._clear_brackets()
            return
        desired = 1 if long_signal else -1 if short_signal else 0
        if desired == 0:
            self._blocked_signal = 0
        elif desired != self._blocked_signal:
            self._pending_target = desired
            self._blocked_signal = 0
        if self._pending_target:
            self._rebalance(self._pending_target, close)

    def _drive_protective_close(self) -> None:
        """保护退出先撤增仓单，只发一次平仓并等真实仓位归零。"""
        trade_id = self.config.instrument_id
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            if not self._protective_close_sent and not pending:
                self.close_all_positions(trade_id, reduce_only=True)
                self._protective_close_sent = True
            return
        if pending:
            return
        self._protective_closing = False
        self._protective_close_sent = False

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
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
                self._clear_brackets()
            return
        self._closing_for_reversal = False
        self._pending_target = 0
        if not self._enter(side, price):
            self._blocked_signal = desired
            return
        # 真实交易所拒绝/取消后，同一连续信号也不得逐 bar 重投。
        self._blocked_signal = desired
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        take_fraction = float(self.config.take_profit_pct) / 100.0
        self._stop_price = price * (1.0 - stop_fraction if desired == 1 else 1.0 + stop_fraction)
        self._take_profit_price = price * (1.0 + take_fraction if desired == 1 else 1.0 - take_fraction)

    def _advance(self, source: float) -> tuple[bool, bool]:
        k_value, d_value = self._update_stochastic_rsi(source)
        ema_roc = self._update_ema_roc(source)
        if k_value is None or d_value is None or ema_roc is None:
            return False, False
        return self._signal_from_values(
            k_value,
            d_value,
            ema_roc,
            float(self.config.percent_change),
        )

    def _update_stochastic_rsi(self, source: float) -> tuple[float | None, float | None]:
        if self._previous_source is None:
            self._previous_source = source
            return None, None

        change = source - self._previous_source
        self._previous_source = source
        self._gains.append(max(change, 0.0))
        self._losses.append(max(-change, 0.0))
        if len(self._gains) < int(self.config.rsi_length):
            return None, None

        average_gain = sum(self._gains) / len(self._gains)
        average_loss = sum(self._losses) / len(self._losses)
        if average_loss == 0.0:
            rsi = 100.0
        elif average_gain == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < int(self.config.stoch_length):
            return None, None

        lowest = min(self._rsi_values)
        highest = max(self._rsi_values)
        raw_stoch = 0.0 if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw_stoch)
        if len(self._raw_stoch_values) < int(self.config.smooth_k):
            return None, None

        k_value = sum(self._raw_stoch_values) / len(self._raw_stoch_values)
        self._k_values.append(k_value)
        if len(self._k_values) < int(self.config.smooth_d):
            return k_value, None
        return k_value, sum(self._k_values) / len(self._k_values)

    def _update_ema_roc(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < int(self.config.roc_length) + 1:
            return None

        previous = self._closes[0]
        roc = 0.0 if previous == 0.0 else 100.0 * (close - previous) / previous
        if self._ema_roc is None:
            self._roc_seed.append(roc)
            if len(self._roc_seed) < self._roc_ema_length:
                return None
            self._ema_roc = sum(self._roc_seed) / len(self._roc_seed)
        else:
            alpha = 2.0 / (self._roc_ema_length + 1.0)
            self._ema_roc = alpha * roc + (1.0 - alpha) * self._ema_roc
        return self._ema_roc

    @staticmethod
    def _signal_from_values(
        k_value: float,
        d_value: float,
        ema_roc: float,
        percent_change: float,
    ) -> tuple[bool, bool]:
        moving = abs(ema_roc) > percent_change / 2.0
        return k_value > d_value and moving, k_value < d_value and moving

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
                strategy_slug="coordinate-sliding-stop-loss", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="coordinate-sliding-stop-loss", instrument_id=str(self.config.instrument_id),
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
        self._protective_close_sent = False
        self._pending_target = 0
        self._blocked_signal = 0
        self._closing_for_reversal = False
        self._protective_closing = False
        self._previous_source = None
        self._gains.clear()
        self._losses.clear()
        self._rsi_values.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
        self._closes.clear()
        self._roc_seed.clear()
        self._ema_roc = None
        self._clear_brackets()

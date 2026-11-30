from __future__ import annotations

from collections import deque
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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)


def _crossed_over(current: float, boundary: float, previous: float, previous_boundary: float) -> bool:
    """Return Pine-compatible crossover state for two consecutive samples."""

    return current > boundary and previous <= previous_boundary


def _crossed_under(current: float, boundary: float, previous: float, previous_boundary: float) -> bool:
    """Return Pine-compatible crossunder state for two consecutive samples."""

    return current < boundary and previous >= previous_boundary


def _cloud_signals(
    *,
    close: float,
    previous_close: float,
    fast_high: float,
    previous_fast_high: float,
    fast_low: float,
    previous_fast_low: float,
    slow_high: float,
    previous_slow_high: float,
    slow_low: float,
    previous_slow_low: float,
    long_stop: float | None,
    short_stop: float | None,
) -> dict[str, bool]:
    """Return entry and exit signals matching the source Pine expressions."""

    long_entry = fast_high < slow_low and _crossed_over(
        close,
        slow_high,
        previous_close,
        previous_slow_high,
    )
    short_entry = fast_low > slow_high and _crossed_under(
        close,
        slow_low,
        previous_close,
        previous_slow_low,
    )
    long_take_profit = fast_low > slow_high and _crossed_under(
        close,
        fast_low,
        previous_close,
        previous_fast_low,
    )
    short_take_profit = fast_high < slow_low and _crossed_over(
        close,
        fast_high,
        previous_close,
        previous_fast_high,
    )
    long_stop_loss = long_stop is not None and _crossed_under(
        close,
        long_stop,
        previous_close,
        long_stop,
    )
    short_stop_loss = short_stop is not None and _crossed_over(
        close,
        short_stop,
        previous_close,
        short_stop,
    )
    return {
        "long_entry": long_entry,
        "short_entry": short_entry,
        "long_exit": long_take_profit or long_stop_loss,
        "short_exit": short_take_profit or short_stop_loss,
    }


class CloudNebulaDualMovingAverageBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 60
    slow_period: PositiveInt = 240
    warmup_days: PositiveInt = 1


class CloudNebulaDualMovingAverageBreakthrough(Strategy):
    """Trade breakouts around fast and slow high-low EMA clouds.

    FMZ strategy 436214 uses one-minute bars. A long entry requires the fast
    cloud below the slow cloud and a close crossover above the slow-cloud high;
    the short side is mirrored. The entry-time extreme of the preceding
    ``slow_period`` closes remains fixed as the stop, while a close crossing the
    fast cloud in the opposite cloud regime provides the take-profit exit.
    """

    def __init__(self, config: CloudNebulaDualMovingAverageBreakthroughConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_high = ExponentialMovingAverage(int(config.fast_period))
        self._fast_low = ExponentialMovingAverage(int(config.fast_period))
        self._slow_high = ExponentialMovingAverage(int(config.slow_period))
        self._slow_low = ExponentialMovingAverage(int(config.slow_period))
        self._prior_closes: deque[float] = deque(maxlen=int(config.slow_period))
        self._previous_close: float | None = None
        self._previous_fast_high: float | None = None
        self._previous_fast_low: float | None = None
        self._previous_slow_high: float | None = None
        self._previous_slow_low: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._pending_reversal: int | None = None
        self._sizing_rejected_side: int | None = None
        self._exit_requested = False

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short and self._exit_requested:
            # 平仓回报已反映为空仓，旧保护位才可以清理。
            self._exit_requested = False
            self._long_stop = None
            self._short_stop = None
        target = self._pending_reversal
        if signals is not None:
            fresh_side = 1 if signals["long_entry"] else -1 if signals["short_entry"] else None
            # 同一突破的确定性 sizing 拒绝必须等待新的信号状态。
            if self._sizing_rejected_side is not None and fresh_side != self._sizing_rejected_side:
                self._sizing_rejected_side = None
            exit_signal = (is_long and signals["long_exit"]) or (is_short and signals["short_exit"])
            if exit_signal:
                self._exit_requested = True
                self._pending_reversal = 1 if signals["long_entry"] else -1 if signals["short_entry"] else None
            if signals["long_entry"]:
                target = 1
            elif signals["short_entry"]:
                target = -1
            elif exit_signal:
                target = 0
            if not exit_signal and (target == 0 or (target == 1 and is_long) or (target == -1 and is_short)):
                self._pending_reversal = None
            elif not exit_signal and target is not None and (is_long or is_short):
                # 单根反手突破更新旧目标，归零信号清除延迟重入。
                self._pending_reversal = target
        if self._has_pending(0 if self._exit_requested else target):
            return

        close = bar.close.as_double()
        if self._exit_requested:
            # 若上一笔退出被拒绝或取消，持仓仍在时继续 reduce-only 平仓。
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._pending_reversal is not None:
            # 突破只出现一根；旧仓确认平掉后才提交新方向。
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            side = OrderSide.BUY if self._pending_reversal == 1 else OrderSide.SELL
            if self._sizing_rejected_side == self._pending_reversal:
                self._pending_reversal = None
                return
            if self._enter(side, close):
                if self._pending_reversal == 1:
                    self._long_stop = min(self._prior_closes)
                    self._short_stop = None
                else:
                    self._short_stop = max(self._prior_closes)
                    self._long_stop = None
                self._pending_reversal = None
            elif self._sizing_rejected_side is not None:
                self._pending_reversal = None
            return
        if signals is None:
            return
        if signals["long_entry"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_reversal = 1
                return
            if self._sizing_rejected_side != 1 and self._enter(OrderSide.BUY, close):
                self._long_stop = min(self._prior_closes)
                self._short_stop = None
        elif signals["short_entry"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_reversal = -1
                return
            if self._sizing_rejected_side != -1 and self._enter(OrderSide.SELL, close):
                self._short_stop = max(self._prior_closes)
                self._long_stop = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast_high.update_raw(high)
        self._fast_low.update_raw(low)
        self._slow_high.update_raw(high)
        self._slow_low.update_raw(low)

        values_ready = all(
            indicator.initialized
            for indicator in (self._fast_high, self._fast_low, self._slow_high, self._slow_low)
        )
        previous_ready = all(
            value is not None
            for value in (
                self._previous_close,
                self._previous_fast_high,
                self._previous_fast_low,
                self._previous_slow_high,
                self._previous_slow_low,
            )
        )
        current_fast_high = float(self._fast_high.value)
        current_fast_low = float(self._fast_low.value)
        current_slow_high = float(self._slow_high.value)
        current_slow_low = float(self._slow_low.value)

        signals: dict[str, bool] | None = None
        if values_ready and previous_ready and len(self._prior_closes) == int(self.config.slow_period):
            signals = _cloud_signals(
                close=close,
                previous_close=float(self._previous_close),
                fast_high=current_fast_high,
                previous_fast_high=float(self._previous_fast_high),
                fast_low=current_fast_low,
                previous_fast_low=float(self._previous_fast_low),
                slow_high=current_slow_high,
                previous_slow_high=float(self._previous_slow_high),
                slow_low=current_slow_low,
                previous_slow_low=float(self._previous_slow_low),
                long_stop=self._long_stop,
                short_stop=self._short_stop,
            )

        self._prior_closes.append(close)
        self._previous_close = close
        self._previous_fast_high = current_fast_high
        self._previous_fast_low = current_fast_low
        self._previous_slow_high = current_slow_high
        self._previous_slow_low = current_slow_low
        return signals if trade else None

    def _has_pending(self, target: int | None = None) -> bool:
        """撤销过时开仓；平仓单在确认前保持占位。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        opposite = (target == 1 and self.portfolio.is_net_short(trade_id)) or (target == -1 and self.portfolio.is_net_long(trade_id))
        for order in pending:
            if order.is_reduce_only:
                continue
            if target is not None and (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            self._sizing_rejected_side = 1 if side == OrderSide.BUY else -1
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
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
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
            emit_order_sizing_rejection(strategy_slug="cloud-nebula-dual-moving-average-breakthrough", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="cloud-nebula-dual-moving-average-breakthrough", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pending_reversal = None
        self._sizing_rejected_side = None
        self._exit_requested = False
        self._fast_high.reset()
        self._fast_low.reset()
        self._slow_high.reset()
        self._slow_low.reset()
        self._prior_closes.clear()
        self._previous_close = None
        self._previous_fast_high = None
        self._previous_fast_low = None
        self._previous_slow_high = None
        self._previous_slow_low = None
        self._long_stop = None
        self._short_stop = None

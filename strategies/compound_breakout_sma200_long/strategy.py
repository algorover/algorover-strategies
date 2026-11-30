from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


class CompoundBreakoutSma200LongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_low: PositiveInt = 7
    lookback_high: PositiveInt = 7
    sma_length: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 250


class CompoundBreakoutSma200Long(Strategy):
    """Larry Connors-style compound breakout long with SMA trend filter.

    FMZ index 3251 (The-Compound-Breakout-Strategy.md). Long when close is above
    SMA(200), below ``lowest(close[1], N)``, and the bar low equals
    ``lowest(low, N)``. Exit when close exceeds ``highest(close[1], N)`` or
    ``highest(high, N)``. Long-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Backtest date inputs omitted. ``notional_fraction``
    replaces Pine percent-of-equity sizing.
    """

    def __init__(self, config: CompoundBreakoutSma200LongConfig) -> None:
        super().__init__(config)
        lb_low = int(config.lookback_low)
        lb_high = int(config.lookback_high)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._exit_requested = False
        self._closes: deque[float] = deque(maxlen=lb_low + 1)
        self._closes_exit: deque[float] = deque(maxlen=lb_high + 1)
        self._lows: deque[float] = deque(maxlen=lb_low)
        self._highs: deque[float] = deque(maxlen=lb_high)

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
        entry_sig, exit_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        pending = self._pending_orders()
        # flat 时若旧开仓仍在途，退出信号仍须先撤销该开仓。
        if exit_sig and (is_long or any(not order.is_reduce_only for order in pending)):
            self._exit_requested = True
        if self._exit_requested:
            for order in pending:
                if order.is_reduce_only:
                    continue
                if (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                    self.cancel_order(order)
            if pending:
                return
            if is_long:
                # 平仓拒绝后保持退出目标，直到真实空仓。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._exit_requested = False
            return
        if pending:
            return
        if entry_sig and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._sma.update_raw(close)
        self._closes.append(close)
        self._closes_exit.append(close)
        self._lows.append(low)
        self._highs.append(high)
        lb_low = int(self.config.lookback_low)
        lb_high = int(self.config.lookback_high)
        if (
            not self._sma.initialized
            or len(self._closes) < lb_low + 1
            or len(self._closes_exit) < lb_high + 1
            or len(self._lows) < lb_low
            or len(self._highs) < lb_high
        ):
            return None
        entry_level = min(list(self._closes)[-lb_low - 1 : -1])
        exit_level = max(list(self._closes_exit)[-lb_high - 1 : -1])
        min_low = min(self._lows)
        max_high = max(self._highs)
        mma = float(self._sma.value)
        entry_sig = close > mma and close < entry_level and low == min_low
        exit_sig = close > exit_level or close > max_high
        if not trade:
            return None
        return entry_sig, exit_sig

    def _pending_orders(self) -> list:
        """合并开放与在途委托，退出期间只撤过期增仓单。"""
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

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
        """按当前权益、持仓和未完成开仓单预留计算受管开仓量。"""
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
        except RuntimeError:
            # 快照不可用时禁止增仓；reduce-only 平仓仍独立执行。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="compound-breakout-sma200-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="compound-breakout-sma200-long", instrument_id=str(self.config.instrument_id),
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
        self._sma.reset()
        self._exit_requested = False
        self._closes.clear()
        self._closes_exit.clear()
        self._lows.clear()
        self._highs.clear()

from __future__ import annotations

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


class CompositeMaReactionFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_a: PositiveInt = 20
    period_b: PositiveInt = 30
    reaction_pct: PositiveFloat = 0.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class CompositeMaReactionFlip(Strategy):
    """Composite EMA pullback reaction long-short flip.

    FMZ index 3735 (复合趋势均线反转交易策略-Composite-Trend-Moving-Average-Reversal-Trading-Strategy.md).
    Executable Pine uses EMA on ``round((periodA+periodB)/2)`` (default 25). Long when
    ``close > ma``, low tags ``ma*(1-reaction_pct/100)``, and close recovers above ``ma``;
    short is the mirror. Same-bar close opposite side then entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``order_fraction`` controls managed sizing.
    """

    def __init__(self, config: CompositeMaReactionFlipConfig) -> None:
        super().__init__(config)
        comp_period = round((int(config.period_a) + int(config.period_b)) / 2)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = ExponentialMovingAverage(comp_period)
        self._pending_target = 0
        self._sizing_blocked_direction = 0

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
        advanced = self._advance(bar, trade=True)
        if advanced is not None:
            up_reaction, down_reaction = advanced
            # sizing 被拒后，旧反应必须先消退，再由新反应事件解锁。
            if ((self._sizing_blocked_direction == 1 and not up_reaction)
                    or (self._sizing_blocked_direction == -1 and not down_reaction)):
                self._sizing_blocked_direction = 0
            if up_reaction and self._sizing_blocked_direction != 1:
                self._pending_target = 1
            elif down_reaction and self._sizing_blocked_direction != -1:
                self._pending_target = -1
        if self._pending_target:
            self._rebalance(self._pending_target, bar.close.as_double())

    def _rebalance(self, desired: int, close: float) -> None:
        """单根反应信号保存到目标成交；已达目标后清除旧事件。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if order.side != target_side or (desired == 1 and is_short) or (desired == -1 and is_long):
                if (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                    self.cancel_order(order)
        if opening:
            return
        if pending:
            # 反手平仓单仍在途时不能清新事件目标；旧单成交后需从 flat 重入。
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            self._pending_target = 0
            return
        if is_long or is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if not self._enter(target_side, close):
            self._pending_target = 0
            self._sizing_blocked_direction = desired

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._ma.update_raw(close)
        if not self._ma.initialized:
            return None

        ma = float(self._ma.value)
        reaction = float(self.config.reaction_pct) / 100.0
        up_threshold = ma * (1.0 - reaction)
        down_threshold = ma * (1.0 + reaction)
        trend_up = close > ma
        trend_down = close < ma
        up_reaction = trend_up and low <= up_threshold and close > ma
        down_reaction = trend_down and high >= down_threshold and close < ma
        if not trade:
            return None
        return up_reaction, down_reaction

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        # 快照 RuntimeError 保留原异常路径；仅确定性 sizing 拒绝进入 correct_input 锁。
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="composite-ma-reaction-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="composite-ma-reaction-flip", instrument_id=str(self.config.instrument_id),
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
        self._ma.reset()
        self._pending_target = 0
        self._sizing_blocked_direction = 0

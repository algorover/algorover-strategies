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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)


def cmo_signal_state(
    closes: tuple[float, ...],
    *,
    length: int,
    top_band: float,
    low_band: float,
    previous: int,
) -> tuple[float | None, int]:
    """Return the source oscillator value and its sticky position state."""
    if length < 1:
        raise ValueError("length must be positive")
    if len(closes) < length + 1:
        return None, previous

    window = closes[-(length + 1) :]
    absolute_momentum = [abs(window[index] - window[index - 1]) for index in range(1, len(window))]
    denominator = sum(absolute_momentum)
    if denominator == 0.0:
        return None, previous

    value = 100.0 * (window[-1] - window[0]) / denominator
    if value > top_band:
        return value, 1
    if value <= low_band:
        return value, -1
    return value, previous


class CmoMomentumArbitrageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 9
    top_band: PositiveFloat = 70.0
    low_band: float = -70.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 1


class CmoMomentumArbitrage(Strategy):
    """Sticky long-short CMO strategy migrated from FMZ strategy 430117."""

    def __init__(self, config: CmoMomentumArbitrageConfig) -> None:
        super().__init__(config)
        if config.low_band >= 0.0:
            raise ValueError("low_band must be negative")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length) + 1)
        self._source_position = 0
        self._last_target: int | None = None
        self._last_cmo: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        self._closes.append(bar.close.as_double())
        if len(self._closes) < int(self.config.length) + 1:
            return None

        self._last_cmo, self._source_position = cmo_signal_state(
            tuple(self._closes),
            length=int(self.config.length),
            top_band=float(self.config.top_band),
            low_band=float(self.config.low_band),
            previous=self._source_position,
        )
        target = -self._source_position if self.config.trade_reverse else self._source_position

        # 每根实时 bar 都按真实持仓收敛目标，反手平仓后信号回摆也需要能重新开仓。
        if trade and not self._has_pending(target):
            if self._rebalance(target, bar.close.as_double()):
                self._last_target = target
        return target

    def _rebalance(self, target: int, price: float) -> bool:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if target == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False  # 保留目标，确认旧仓已平后再重试。
            if not is_long:
                return self._enter(OrderSide.BUY, price)
        elif target == -1:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            if not is_short:
                return self._enter(OrderSide.SELL, price)
        return True

    def _has_pending(self, target: int | None = None) -> bool:
        """按最新持仓目标撤销过期开仓，等待撤单回报后再收敛。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        opposite = (target == 1 and self.portfolio.is_net_short(trade_id)) or (target == -1 and self.portfolio.is_net_long(trade_id))
        for order in pending:
            if order.is_reduce_only:
                continue
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))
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
            emit_order_sizing_rejection(strategy_slug="cmo-momentum-arbitrage", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="cmo-momentum-arbitrage", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._source_position = 0
        self._last_target = None
        self._last_cmo = None

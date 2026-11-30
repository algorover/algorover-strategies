from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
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


def cmo_absolute_average(closes: list[float], lengths: tuple[int, int, int]) -> float | None:
    """Return the Pine CMO absolute average, or no value after a zero denominator."""
    if len(closes) < max(lengths) + 1:
        return None
    momentum = [current - previous for previous, current in zip(closes, closes[1:])]
    ratios: list[float] = []
    for length in lengths:
        window = momentum[-length:]
        absolute_sum = sum(abs(value) for value in window)
        if absolute_sum == 0.0:
            return None
        ratios.append(sum(window) / absolute_sum)
    return abs(100.0 * sum(ratios) / 3.0)


def cmo_regime(
    previous: int,
    value: float | None,
    top_band: float,
    low_band: float,
) -> int:
    """Return the sticky Pine regime: upper is long and lower is short."""
    if value is not None and value > top_band:
        return 1
    if value is not None and value < low_band:
        return -1
    return previous


def regime_side(regime: int, trade_reverse: bool) -> OrderSide | None:
    """Map the raw Pine regime to its configured order side."""
    effective = -regime if trade_reverse else regime
    if effective == 1:
        return OrderSide.BUY
    if effective == -1:
        return OrderSide.SELL
    return None


class CmoOscillatorTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length1: PositiveInt = 5
    length2: PositiveInt = 10
    length3: PositiveInt = 20
    top_band: float = 58.0
    low_band: float = 5.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 2


class CmoOscillatorTradingStrategy(Strategy):
    """FMZ 427300 sticky three-window absolute CMO strategy.

    The source enters long above the upper band and short below the lower band.
    Values inside the bands retain the prior regime, so an opposite extreme is
    the only signal that reverses an established position.
    """

    def __init__(self, config: CmoOscillatorTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.top_band < 1.0:
            raise ValueError("top_band must be >= 1")
        if config.low_band < 0.0:
            raise ValueError("low_band must be >= 0")
        if config.low_band >= config.top_band:
            raise ValueError("low_band must be below top_band")
        self.instrument: Instrument | None = None
        self._lengths = (int(config.length1), int(config.length2), int(config.length3))
        self._closes: deque[float] = deque(maxlen=max(self._lengths) + 1)
        self._regime = 0
        self._pending_reversal: OrderSide | None = None
        self._reversal_price: float | None = None
        self._sizing_rejected_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type:
            self._advance(bar, trade=True)

    def _advance(self, bar: Bar, trade: bool) -> None:
        close = bar.close.as_double()
        self._closes.append(close)
        value = cmo_absolute_average(list(self._closes), self._lengths)
        self._regime = cmo_regime(
            self._regime,
            value,
            float(self.config.top_band),
            float(self.config.low_band),
        )
        if not trade or self.instrument is None:
            return
        side = regime_side(self._regime, self.config.trade_reverse)
        # sticky regime 不是新指令；拒绝后只有 regime 变向或归零才重新开仓。
        if self._sizing_rejected_side is not None and side != self._sizing_rejected_side:
            self._sizing_rejected_side = None
        # 每根 bar 刷新反手目标；撤单和平仓成交回调只能使用最新 regime。
        if self._pending_reversal is not None:
            self._pending_reversal = side if side is not None and not self._already_on_side(side) else None
            self._reversal_price = close if self._pending_reversal is not None else None
        if self._has_pending_orders(side):
            return
        if side is None or self._already_on_side(side):
            return
        if self.portfolio.is_flat(self.config.instrument_id):
            if side != self._sizing_rejected_side:
                self._enter(side, close)
            return
        self._pending_reversal = side
        self._reversal_price = close
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _already_on_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _has_pending_orders(self, target_side: OrderSide | None = None) -> bool:
        """撤销与最新方向冲突的开仓单，等异步撤单确认后再重新判仓。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = target_side is None or order.side != target_side or not self.portfolio.is_flat(trade_id)
            if stale and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            self._sizing_rejected_side = side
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
            emit_order_sizing_rejection(strategy_slug="cmo-oscillator-trading-strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="cmo-oscillator-trading-strategy", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_order_filled(self, event: OrderFilled) -> None:
        """平仓成交后按最新 regime 和真实空仓重试，不能沿用过时反手方向。"""
        side = regime_side(self._regime, self.config.trade_reverse)
        if side is None or self._pending_reversal != side:
            self._pending_reversal = None
            self._reversal_price = None
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending_orders(side):
            return
        if side == self._sizing_rejected_side:
            self._pending_reversal = None
            self._reversal_price = None
            return
        price = self._reversal_price or event.last_px.as_double()
        if self._enter(side, price):
            self._pending_reversal = None
            self._reversal_price = None
        elif self._sizing_rejected_side == side:
            self._pending_reversal = None
            self._reversal_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._regime = 0
        self._pending_reversal = None
        self._reversal_price = None
        self._sizing_rejected_side = None

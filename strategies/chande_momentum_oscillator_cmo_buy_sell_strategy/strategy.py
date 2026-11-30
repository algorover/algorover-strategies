# 原逻辑作者 tradedots，MPL-2.0。
from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "chande-momentum-oscillator-cmo-buy-sell-strategy"


class ChandeMomentumOscillatorCmoBuySellStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_source: str = 'close'
    cmo_period: PositiveInt = 9
    signal_period: PositiveInt = 9
    cooldown_period: PositiveInt = 5
    overbought: int = 40
    oversold: int = -40
    order_direction: str = 'both'
    enable_orders: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class Signal:
    """计算 CMO 及柱差，分别维护两个方向的信号计数器。"""

    def __init__(self, config: ChandeMomentumOscillatorCmoBuySellStrategyConfig) -> None:
        self.config = config
        if config.order_direction not in ("both", "long_only", "short_only"):
            raise ValueError("order_direction must be both, long_only, or short_only")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be below overbought")
        if config.price_source not in ("close", "open", "high", "low", "hl2", "hlc3", "ohlc4"):
            raise ValueError("Unsupported price_source")
        self._changes = deque(maxlen=config.cmo_period)
        self._alpha = 2.0 / (config.signal_period + 1)
        self._source: float | None = None
        self.cmo: float | None = None
        self.signal: float | None = None
        self.histogram: float | None = None
        self.buy_counter = self.sell_counter = config.cooldown_period
        self.exit_side = 0

    def update(self, bar: Bar) -> int | None:
        self.exit_side = 0
        high, low, close, opened = (value.as_double() for value in (bar.high, bar.low, bar.close, bar.open))
        source = {
            "close": close, "open": opened, "high": high, "low": low, "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0, "ohlc4": (opened + high + low + close) / 4.0,
        }[self.config.price_source]
        previous, self._source = self._source, source
        if previous is None:
            return None
        self._changes.append(source - previous)
        if len(self._changes) < self.config.cmo_period:
            return None
        activity = sum(abs(delta) for delta in self._changes)
        previous_histogram = self.histogram
        if activity > 0.0:
            self.cmo = 100.0 * sum(self._changes) / activity
            self.signal = self.cmo if self.signal is None else self.signal + self._alpha * (self.cmo - self.signal)
            self.histogram = self.cmo - self.signal
        else:
            self.cmo = self.histogram = None
        if self.signal is None:
            return None
        sell_zone = self.signal > self.config.overbought
        buy_zone = self.signal < self.config.oversold
        cooldown = self.config.cooldown_period
        target = None
        if self.histogram is not None and previous_histogram is not None:
            if sell_zone and 0 < self.histogram < previous_histogram and self.config.order_direction != "long_only":
                if self.sell_counter >= cooldown:
                    target = -1
                    self.sell_counter, self.buy_counter = 0, cooldown
                else:
                    self.sell_counter += 1
            elif buy_zone and previous_histogram < self.histogram <= 0 and self.config.order_direction != "short_only":
                if self.buy_counter >= cooldown:
                    target = 1
                    self.buy_counter, self.sell_counter = 0, cooldown
                else:
                    self.buy_counter += 1
        if self.signal < self.config.overbought:
            self.sell_counter = cooldown
        if self.signal > self.config.oversold:
            self.buy_counter = cooldown
        # 平仓和开仓判据分开。当前持仓符合退出方向时，恢复该侧计数器。
        self.exit_side = (1 if sell_zone else -1 if buy_zone else 0) if self.config.enable_orders else 0
        return target if self.config.enable_orders else None

    def confirm_exit_signal(self, side: int) -> None:
        if side == self.exit_side:
            if side == 1:
                self.buy_counter = self.config.cooldown_period
            elif side == -1:
                self.sell_counter = self.config.cooldown_period


class ChandeMomentumOscillatorCmoBuySellStrategy(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: ChandeMomentumOscillatorCmoBuySellStrategyConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _signal(self, bar: Bar) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data)

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _working(self):
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return [order for order in (*orders, *inflight) if not order.is_closed]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if bar.ts_event <= self._last_bar_ns:
            return
        target = self._signal(bar)
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        if side != 0 and side == self._signals.exit_side:
            self._signals.confirm_exit_signal(side)
        if target is None and side != 0 and side == self._signals.exit_side:
            target = 0
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        if position is not None and self._stop_hit(position, bar):
            self._exit_latched = True

        orders = self._working()
        if self._opening is not None and not self._opening.is_closed:
            orders.append(self._opening)
        if orders:
            # 开仓市价单跨过一根完整 K 线仍未终结时尝试撤单，确认前继续计入预留。
            opening_orders = {order.client_order_id: order for order in orders if not order.is_reduce_only}
            for order in opening_orders.values():
                if not order.is_pending_cancel and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
            # 即使撤单尚未确认，也立即保护已成交的实际仓位；仅减仓单不重复提交。
            if self._exit_latched and position is not None and not any(order.is_reduce_only for order in orders):
                self.close_position(position, reduce_only=True)
            return
        self._cancel_requested.clear()
        if self._exit_latched:
            if position is not None:
                self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        if self._positions() or self._working() or self._exit_latched:
            return
        position_id, target, price = self._deferred_entry
        if event.position_id != position_id:
            return
        self._deferred_entry = None
        self._enter(target, price)

    def _stop_hit(self, position, bar: Bar) -> bool:
        # 保护按实际成交均价重建，进程重启后也可计算。
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = self.config.stop_loss_pct
        if position.is_long:
            return bar.low.as_double() * 100 <= entry * (100 - pct)
        return bar.high.as_double() * 100 >= entry * (100 + pct)

    def _enter(self, target: int, price: float) -> None:
        if self._rejected_target == target:
            return
        quantity = self._qty(price)
        if quantity is None:
            self._rejected_target = target
            return
        self._opening_target = target
        self._opening = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(self._opening)

    def on_order_denied(self, event) -> None:
        if self._opening is not None and event.client_order_id == self._opening.client_order_id:
            self._rejected_target = self._opening_target

    def on_order_rejected(self, event) -> None:
        self.on_order_denied(event)

    def _qty(self, price: float):
        # 风控使用账户当前权益、实际持仓和未终结开仓订单的预留。
        instrument = self.instrument
        assert instrument is not None
        c = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [c.instrument_id], fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id), error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(c.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = Signal(self.config)
        self._last_bar_ns = -1
        self._deferred_entry: tuple[PositionId, int, float] | None = None
        self._opening = None
        self._opening_target: int | None = None
        self._rejected_target: int | None = None
        self._cancel_requested = set()
        self._exit_latched = False

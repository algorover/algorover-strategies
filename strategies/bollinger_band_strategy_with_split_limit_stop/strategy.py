from __future__ import annotations

from collections import deque
import json
from statistics import pstdev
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


STRATEGY_SLUG = "bollinger-band-strategy-with-split-limit-stop"


class BollingerSplitAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    band_length: PositiveInt = 20
    band_multiple: PositiveInt = 2
    max_entries: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class Signal:
    def __init__(self,config) -> None:
        if config.band_length < 2 or config.band_multiple ** 2 >= config.band_length - 1:
            raise ValueError("Band settings can produce simultaneous opposing entries.")
        self.config = config
        self.closes = deque(maxlen=max(3,config.band_length))
        self.previous = None
        self.side = 0
        self.position = None
        self.observed_side = 0
        self.saved_bands = {1:0.0,-1:0.0}
        self.shifted = {1:False,-1:False}
        self.active = self.previous_protection = None
        self.entries = set()
        self.tracked_position = None

    def observe_position(self,side,position) -> None:
        self.side,self.position = side,position
        if position is None:
            return
        key = str(position.id)
        if self.tracked_position is not None and self.tracked_position != key:
            self.entries.clear()
        self.tracked_position = key

    def update(self,bar,historical=False) -> int | None:
        close = bar.close.as_double()
        self.closes.append(close)
        n = self.config.band_length
        if len(self.closes) < n:
            return None
        sample = list(self.closes)[-n:]
        middle = sum(sample)/n
        spread = self.config.band_multiple*pstdev(sample)
        lower,upper = middle-spread,middle+spread
        previous,self.previous = self.previous,(close,lower,middle,upper)
        if historical or previous is None:
            return None

        old_close,old_low,old_mid,old_high = previous
        side = self.side
        if side and self.observed_side == 0:
            # 仓位由零变非零时，锁定前一根的对侧边界。
            self.saved_bands[side] = old_high if side > 0 else old_low
        if not side:
            self.shifted = {1:False,-1:False}
        self.observed_side = side

        self.previous_protection,self.active = self.active,None
        if self.position is not None:
            entry = float(self.position.avg_px_open)
            if (side > 0 and old_close <= old_mid and close > middle
                    or side < 0 and old_close >= old_mid and close < middle):
                self.shifted[side] = True
            diff = self.saved_bands[side]-entry
            stop = middle if self.shifted[side] else entry-diff
            self.active = (str(self.position.id),side,stop,entry+.5*diff)

        long_signal = old_close <= old_low and close > lower
        short_signal = old_close >= old_high and close < upper
        if self.position is None:
            return 1 if long_signal else -1 if short_signal else None
        entry = float(self.position.avg_px_open)
        last_two = list(self.closes)[:-1][-2:]
        long_add = entry-.5*(self.saved_bands[1]-entry)
        short_add = entry-.5*(self.saved_bands[-1]-entry)
        # 原追加条件只看前两根，且两侧用各自的锁定边界。
        if long_signal and any(p < long_add for p in last_two):
            return 1
        if short_signal and any(p > short_add for p in last_two):
            return -1
        return None

    def protection_hit(self,position,bar) -> bool:
        levels = self.previous_protection
        side = 1 if position.is_long else -1
        if levels is None or levels[:2] != (str(position.id),side):
            return False
        _,_,stop,take = levels
        low,high = bar.low.as_double(),bar.high.as_double()
        return low <= stop or high >= take if side > 0 else high >= stop or low <= take

    def save(self) -> dict[str,bytes]:
        state = self.observed_side,self.saved_bands,self.shifted,self.active,sorted(self.entries),self.tracked_position
        return {"source_bands":json.dumps(state).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        packed = state.get("source_bands")
        if packed is None:
            return
        self.observed_side,bands,shifted,active,entries,self.tracked_position = json.loads(packed)
        self.saved_bands={int(k):v for k,v in bands.items()}
        self.shifted={int(k):v for k,v in shifted.items()}
        self.active=tuple(active) if active else None
        self.entries=set(entries)


class BollingerSplitAverage(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: BollingerSplitAverageConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
            self.log.error(f"Linear instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _signal(self, bar: Bar, historical: bool = False) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar, historical=historical)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data, historical=True)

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
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        self._signals.observe_position(side, position)
        target = self._signal(bar)
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        # 显式全平信号与止损都持续到空仓，以保护尚在撤单中的部分成交。
        if position is not None and (self._stop_hit(position, bar) or target == 0):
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
        if position is not None and target == side:
            if 0 < len(self._signals.entries) < self.config.max_entries:
                self._enter(target, price)
            return
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and not self._positions():
            self._signals.entries.clear()
            self._signals.tracked_position = None
            self._signals.active = None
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
        if self._signals.protection_hit(position, bar):
            return True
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

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)

    def on_order_filled(self, event) -> None:
        # 部分成交即占一层。同一开仓订单的后续成交只推进实际仓量，不再计层。
        opening = self._opening
        if opening is not None and event.client_order_id == opening.client_order_id:
            self._signals.entries.add(str(event.client_order_id))

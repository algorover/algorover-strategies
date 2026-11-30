from __future__ import annotations

from collections import deque
from datetime import date,datetime,timedelta
from zoneinfo import ZoneInfo
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide,OrderType
from nautilus_trader.model.orders import OrderList
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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

STRATEGY_SLUG = "ny-opening-range-breakout-ma-stop"


class StockNyOpeningRangeBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cutoff_minutes: PositiveInt
    target_multiple: float
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


_NY=ZoneInfo("America/New_York")


class NyOpeningRangeSignal:
    """等 09:30–09:44 十五根齐备，只消耗第一次前根收盘突破。"""

    def __init__(self,cfg: StockNyOpeningRangeBracketConfig) -> None:
        self._cutoff=cfg.cutoff_minutes
        self._day: date | None=None
        self._minutes: set[int]=set()
        self._high=0.0
        self._low=0.0
        self._previous: float | None=None
        self._consumed=False

    def update(self,stamp: int,high: float,low: float,close: float) -> float | None:
        local=datetime.fromtimestamp(stamp//10**9,tz=_NY)
        day=local.date()
        minute=local.hour*60+local.minute
        if day!=self._day:
            self._day=day
            self._minutes.clear()
            self._previous=None
            self._high=self._low=0.0
            self._consumed=False
        previous,self._previous=self._previous,close
        if local.weekday()>=5 or local.second!=0:
            return None
        if 570<=minute<585:
            self._minutes.add(minute)
            self._high=max(self._high,high)
            self._low=low if self._low==0 else min(self._low,low)
            return None
        if not 585<=minute<self._cutoff or len(self._minutes)!=15 or self._consumed:
            return None
        if previous is not None and previous>self._high:
            self._consumed=True
            return self._low
        return None


class StockNyOpeningRangeBracket(Strategy):
    def __init__(self, config: StockNyOpeningRangeBracketConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.bar_type.spec.timedelta.value != 60_000_000_000 or config.instrument_id.venue.value != "ALPACA":
            raise ValueError("The opening range requires Alpaca one-minute bars")
        if not 600 <= config.cutoff_minutes <= 960 or not 1 <= config.target_multiple <= 5:
            raise ValueError("Invalid opening-range time or target multiple")
        super().__init__(config)
        self.instrument = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        if bar.bar_type != self.config.bar_type or bar.ts_event <= self._last_bar_ns:
            return
        price = float(bar.close)
        if not isfinite(price) or price <= 0:
            return
        self._last_bar_ns = bar.ts_event
        stop = self._signal.update(bar.ts_event,float(bar.high),float(bar.low),price)
        enter = stop is not None
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    if order.client_order_id not in self._cancel_requested:
                        self._cancel_requested.add(order.client_order_id)
                        self.cancel_order(order)
                return
            if positions:
                if not self._close_requested:
                    self._close_requested = True
                    for position in positions:
                        self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
            self._close_requested = False
            self._cancel_requested.clear()
            return
        if positions or working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price,stop)

    def _submit_entry(self, price: float, stop: float) -> None:
        if not 0 < stop < price:
            # 前根突破后本根可跳回区间下方，不能向券商提交失效的括号。
            self.log.warning("Rejected invalid opening-range bracket geometry")
            return
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            budget = snapshot.current_equity * float(self.config.leverage)
            nominal = float(self.config.entry_base_quantity) * price
            size_multiplier = nominal / budget if budget > 0 else 1.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(
                    int(raw) if self.config.instrument_id.venue.value == "ALPACA" else raw,
                    round_down=True,
                ),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": float(quantity),
            },
        )
        target = price + (price-stop)*self.config.target_multiple
        bracket = self.order_factory.bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            sl_trigger_price=instrument.make_price(stop),
            tp_price=instrument.make_price(target),
        )
        entry, stop_order, target_order = bracket.orders
        # 工厂顺序为入场/止损/止盈，Alpaca 适配器需入场/止盈/止损。
        # 只重排原订单对象，保留联动 ID 和父单关系。
        self.submit_order_list(OrderList(bracket.id,[entry,target_order,stop_order]))

    def on_order_canceled(self,event) -> None:
        if event.instrument_id==self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            self.on_order_rejected(event)

    def on_order_cancel_rejected(self,event) -> None:
        if event.instrument_id==self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self,event) -> None:
        if event.instrument_id==self.config.instrument_id:
            order=self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only:
                self._exit_latched=True
                self._close_requested=False

    def on_order_denied(self,event) -> None:
        self.on_order_rejected(event)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = NyOpeningRangeSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False

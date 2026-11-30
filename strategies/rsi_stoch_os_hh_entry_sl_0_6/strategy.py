from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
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

STRATEGY_SLUG = "rsi-stoch-os-hh-entry-sl-0-6"


class OversoldHigherHighStopLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt
    rsi_oversold: PositiveInt
    stoch_length: PositiveInt
    stoch_smooth: PositiveInt
    stoch_oversold: PositiveInt
    stoch_overbought: PositiveInt
    source_stop_pct: float
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class WilderRsi:
    def __init__(self, rsi_length: int) -> None:
        self.rsi_length = rsi_length
        self._previous_close = None
        self._seed_count = 0
        self._gain = 0.0
        self._loss = 0.0
        self.rsi: float | None = None

    def update(self, close: float) -> float | None:
        """返回 Wilder RSI，首批涨跌平均尚未齐备时返回 None。"""
        previous = self._previous_close
        self._previous_close = close
        if previous is None:
            return None

        gain, loss = max(close - previous, 0.0), max(previous - close, 0.0)
        length = self.rsi_length
        if self._seed_count < length:
            self._seed_count += 1
            self._gain += gain
            self._loss += loss
            if self._seed_count < length:
                return None
            self._gain /= length
            self._loss /= length
        else:
            self._gain = (self._gain * (length - 1) + gain) / length
            self._loss = (self._loss * (length - 1) + loss) / length
        if self._loss == 0:
            self.rsi = 100.0
        else:
            self.rsi = 100.0 - 100.0 / (1.0 + self._gain / self._loss)
        return self.rsi



class OversoldHigherHigh:
    """上一根 RSI 与随机 K 均超卖，再有更高的高点才开多。"""

    def __init__(self, config: OversoldHigherHighStopLongConfig) -> None:
        self._config=config
        self._rsi=WilderRsi(config.rsi_length)
        self._ranges: deque[tuple[float,float]]=deque(maxlen=config.stoch_length)
        self._raw: deque[float]=deque(maxlen=config.stoch_smooth)
        self._prior_high: float | None=None
        self._prior_rsi: float | None=None
        self.k: float | None=None

    def update(self, close: float, high: float, low: float) -> tuple[bool,bool]:
        enter = (
            self._prior_high is not None and high > self._prior_high
            and self._prior_rsi is not None and self._prior_rsi <= self._config.rsi_oversold
            and self.k is not None and self.k <= self._config.stoch_oversold
        )
        self._prior_high=high
        self._prior_rsi=self._rsi.update(close)
        self._ranges.append((high,low))
        if len(self._ranges)==self._ranges.maxlen:
            top=max(h for h,_ in self._ranges)
            bottom=min(l for _,l in self._ranges)
            if top>bottom:
                self._raw.append(100*(close-bottom)/(top-bottom))
        self.k=sum(self._raw)/len(self._raw) if len(self._raw)==self._raw.maxlen else None
        return enter, self.k is not None and self.k >= self._config.stoch_overbought


class OversoldHigherHighStopLong(Strategy):
    def __init__(self, config: OversoldHigherHighStopLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 < config.source_stop_pct < 100:
            raise ValueError("source_stop_pct must lie between zero and 100")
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
        enter, exit_signal = self._signal.update(price, float(bar.high), float(bar.low))
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if not positions and any(self._is_source_stop(order) for order in working):
            self._exit_latched = True
        if positions and (
            exit_signal or any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                or (
                    not any(self._is_source_stop(order) for order in working)
                    and price <= float(position.avg_px_open) * (1 - self.config.source_stop_pct / 100)
                )
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    if (not order.is_reduce_only or self._is_source_stop(order)) and order.client_order_id not in self._cancel_requested:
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
        if positions:
            self._sync_source_stop(positions[0], working, inflight, price)
            return
        if working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    @staticmethod
    def _is_source_stop(order) -> bool:
        return order.is_reduce_only and "source-stop" in (getattr(order, "tags", None) or ())

    def _sync_source_stop(self, position, working, inflight, price: float) -> None:
        """仅在入场终结后为真实成交数量挂原生停止单。"""
        if inflight or any(not order.is_reduce_only for order in working):
            return
        stop = self.instrument.make_price(float(position.avg_px_open) * (1 - self.config.source_stop_pct / 100))
        old = next((order for order in working if self._is_source_stop(order)), None)
        if old is not None:
            if old.trigger_price != stop or old.leaves_qty != position.quantity:
                # Binance 只允许原位修改限价单。等待旧停止单终结后再补足实仓。
                if old.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(old.client_order_id)
                    self.cancel_order(old)
            return
        if not working:
            if float(stop) >= price:
                # 价格跨过舍入后的止损时直接减仓，避免新条件单被拒。
                self._exit_latched = self._close_requested = True
                self.close_position(position, reduce_only=True)
                return
            self.submit_order(self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=position.quantity,
                trigger_price=stop,
                reduce_only=True,
                tags=["source-stop"],
            ))

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            if self._is_source_stop(order):
                # 原生保护明确被拒后，不在缺保护状态继续持仓。
                self._exit_latched = True
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def _submit_entry(self, price: float) -> None:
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
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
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
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = OversoldHigherHigh(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False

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

STRATEGY_SLUG = "btc-30m-script"


class BtcMomentumFlowLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt
    stochastic_length: PositiveInt
    smooth_k: PositiveInt
    smooth_d: PositiveInt
    oversold: float
    overbought: float
    mfi_buy: float
    mfi_sell: float
    fast_length: PositiveInt
    slow_length: PositiveInt
    signal_length: PositiveInt
    oscillator_sma: bool
    signal_sma: bool
    source_stop_pct: float
    entry_cash: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2 / (length + 1)
        self.value: float | None = None

    def update(self, sample: float) -> float:
        """以第一个有效输入初始化，随后递推指数平均。"""
        if self.value is None:
            self.value = sample
        else:
            self.value += self.alpha * (sample - self.value)
        return self.value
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



class RollingMean:
    """收集最近有效样本。未有足够样本时返回缺值。"""

    def __init__(self, length: int) -> None:
        self._history = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self._history.append(value)
        return sum(self._history) / len(self._history) if len(self._history) == self._history.maxlen else None


class BtcSignal:
    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._rsi = WilderRsi(cfg.rsi_length)
        self._rsis = deque(maxlen=cfg.stochastic_length)
        self._k = RollingMean(cfg.smooth_k)
        self._d = RollingMean(cfg.smooth_d)
        self._prior_difference = None
        oscillator_average = RollingMean if cfg.oscillator_sma else Ema
        self._fast = oscillator_average(cfg.fast_length)
        self._slow = oscillator_average(cfg.slow_length)
        self._signal = (RollingMean if cfg.signal_sma else Ema)(cfg.signal_length)
        self._prior_typical = None
        self._flows = deque(maxlen=14)

    def update(self, high: float, low: float, close: float, volume: float) -> tuple[bool, bool]:
        typical = (high + low + close) / 3
        prior, self._prior_typical = self._prior_typical, typical
        if prior is not None:
            flow = typical * volume
            self._flows.append((flow if typical > prior else 0, flow if typical < prior else 0))
        mfi = None
        if len(self._flows) == self._flows.maxlen:
            positive = sum(up for up, _ in self._flows)
            negative = sum(down for _, down in self._flows)
            if positive + negative > 0:
                mfi = 100 * positive / (positive + negative)

        rsi = self._rsi.update(close)
        if rsi is not None:
            self._rsis.append(rsi)
        normalized = None
        if len(self._rsis) == self._rsis.maxlen:
            upper, lower = max(self._rsis), min(self._rsis)
            if upper > lower:
                normalized = 100 * (rsi - lower) / (upper - lower)
        k = self._k.update(normalized)
        d = self._d.update(k)
        difference = k - d if k is not None and d is not None else None
        prior_difference, self._prior_difference = self._prior_difference, difference
        fast, slow = self._fast.update(close), self._slow.update(close)
        if fast is None or slow is None:
            return False, False
        macd = fast - slow
        signal = self._signal.update(macd)
        if any(v is None for v in (signal, prior_difference, difference, mfi)):
            return False, False
        cfg = self._cfg
        buy = prior_difference <= 0 < difference and k < cfg.oversold and macd < signal and mfi < cfg.mfi_buy
        sell = prior_difference >= 0 > difference and k > cfg.overbought and macd > signal and mfi > cfg.mfi_sell
        return buy, sell


class BtcMomentumFlowLong(Strategy):
    def __init__(self, config: BtcMomentumFlowLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not isfinite(config.entry_cash) or config.entry_cash <= 0 or not 0 <= config.source_stop_pct < 100:
            raise ValueError("invalid source cash or stop distance")
        if not 0 <= config.oversold < config.overbought <= 100 or not 0 <= config.mfi_buy < config.mfi_sell <= 100:
            raise ValueError("invalid oscillator thresholds")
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
        high, low, close, volume = map(float, (bar.high, bar.low, bar.close, bar.volume))
        if not all(isfinite(price) and price > 0 for price in (high, low, close)) or not isfinite(volume) or volume < 0:
            return
        self._last_bar_ns = bar.ts_event
        buy, sell = self._signal.update(high, low, close, volume)
        if not allow_orders or self.instrument is None:
            return
        positions, working, inflight = self._state()
        if positions:
            average = float(positions[0].avg_px_open)
            self._close_latched |= sell or close <= average * (1 - self.config.stop_loss_pct / 100)
            if buy and self.config.source_stop_pct and not self._close_latched:
                # 只有持仓后的买入信号能观察均价，首次空仓买入不主动补挂止损。
                trigger = average * (1 - self.config.source_stop_pct / 100)
                if trigger != self._source_trigger and close <= trigger:
                    self._close_latched = True
                else:
                    self._source_trigger = trigger
        if self._close_latched or positions:
            self._reconcile()
        elif buy and not working and not inflight:
            self._submit_entry(close)

    def _state(self):
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return (
            self.cache.positions_open(**filters),
            self.cache.orders_open(**filters),
            self.cache.orders_inflight(**filters),
        )

    def _cancel(self, order) -> None:
        if order.client_order_id not in self._cancel_requested:
            self._cancel_requested.add(order.client_order_id)
            self.cancel_order(order)

    def _reconcile(self) -> None:
        """终结旧保护后再挂新单，或者用真实余量平仓。"""
        positions, working, inflight = self._state()
        position = positions[0] if positions else None
        stops = [o for o in working if "source-exit" in (getattr(o, "tags", None) or ())]
        if self._close_latched:
            for order in working:
                if not order.is_reduce_only or order in stops:
                    self._cancel(order)
            if working or inflight:
                return
            if position is not None:
                if not self._close_requested:
                    self._close_requested = True
                    self.close_position(position, reduce_only=True)
                return
            self._close_latched = self._close_requested = False

        if position is None:
            for order in stops:
                self._cancel(order)
            self._source_trigger = None
            return
        if self._source_trigger is None:
            return
        rounded = self.instrument.make_price(self._source_trigger)
        if float(rounded) <= 0:
            return
        if stops:
            for order in stops:
                if order.trigger_price != rounded or order.leaves_qty != position.quantity:
                    self._cancel(order)
            return
        if any(order.is_reduce_only for order in inflight):
            return
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.SELL, quantity=position.quantity,
            trigger_price=rounded, reduce_only=True, tags=["source-exit"],
        ))

    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self.instrument is not None:
            self._reconcile()

    def on_position_changed(self, event) -> None:
        self.on_position_opened(event)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._source_trigger = None
        self._close_latched = True
        self._reconcile()

    def on_order_accepted(self, event) -> None:
        # 风控意图产生时还在路上的入场单，需要在确认后立即撤余量。
        if event.instrument_id == self.config.instrument_id and self._close_latched:
            self._reconcile()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only and "source-exit" not in (order.tags or ()):
                self._close_requested = False
            self._reconcile()

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only and "source-exit" not in (order.tags or ()):
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 固定现金目标经托管定量折为当前权益预算的倍率。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = float(self.config.entry_cash) / budget if budget > 0 else 1.0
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
        self._signal = BtcSignal(self.config)
        self._last_bar_ns = -1
        self._source_trigger = None
        self._close_latched = self._close_requested = False
        self._cancel_requested = set()

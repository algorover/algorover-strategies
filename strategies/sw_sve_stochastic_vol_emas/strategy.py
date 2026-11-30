# 原始逻辑作者：Sergio Waldoke。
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

STRATEGY_SLUG = "sw-sve-stochastic-vol-emas"


class StochasticVolumeEmaLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt
    smooth_length: PositiveInt
    overbought: float
    oversold: float
    fast_ema: PositiveInt
    slow_ema: PositiveInt
    volume_length: PositiveInt
    volume_increase_pct: float
    signal_stop_pct: float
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

class StochVolumeState:
    """复现随机指标、量能与 EMA 入场及虚拟持仓的退出门闩。"""

    def __init__(self, config: StochasticVolumeEmaLongConfig) -> None:
        self._config = config
        self._highs: deque[float] = deque(maxlen=config.stoch_length)
        self._lows: deque[float] = deque(maxlen=config.stoch_length)
        self._ks: deque[float] = deque(maxlen=config.smooth_length)
        self._volumes: deque[float] = deque(maxlen=config.volume_length)
        self._fast = Ema(config.fast_ema)
        self._slow = Ema(config.slow_ema)
        self._prior: tuple[float,float] | None = None
        self._prior_cross_up = False
        self._mid_seen = False
        self._active = False
        self.stop_level: float | None = None

    def update(self, close: float, opening: float, high: float, low: float, volume: float) -> tuple[bool,bool]:
        cfg = self._config
        prior_fast, prior_slow = self._fast.value, self._slow.value
        fast, slow = self._fast.update(close), self._slow.update(close)
        green = close > opening
        ema_buy = prior_fast is not None and prior_slow is not None and prior_fast <= prior_slow and (
            fast > slow and fast > prior_fast and slow > prior_slow and green
        )
        ema_sell = prior_fast is not None and prior_slow is not None and prior_fast >= prior_slow and fast < slow
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        volume_average = sum(self._volumes)/len(self._volumes)
        enough_volume = len(self._volumes) == cfg.volume_length and volume_average > 0 and (
            volume/volume_average >= 1+cfg.volume_increase_pct/100
        )

        bottom, top = min(self._lows), max(self._highs)
        stoch_buy = stoch_sell = in_mid = cross_up = False
        if len(self._highs) == cfg.stoch_length and top > bottom:
            k = 100*(close-bottom)/(top-bottom)
            self._ks.append(k)
            if len(self._ks) == cfg.smooth_length:
                d = sum(self._ks)/len(self._ks)
                in_mid = all(cfg.oversold*1.75 < value < cfg.overbought for value in (k,d))
                self._mid_seen = self._mid_seen or in_mid
                stoch_sell = k <= cfg.oversold and d <= cfg.oversold and self._mid_seen
                if self._prior is not None:
                    old_k, old_d = self._prior
                    cross_up = old_k <= old_d and k > d
                    cross_down = old_k >= old_d and k < d
                    growing = k > old_k and d > old_d
                    stoch_buy = growing and green and enough_volume and (
                        self._prior_cross_up or (cross_up and k <= cfg.oversold and d <= cfg.oversold)
                    )
                    stoch_sell = stoch_sell or (
                        cross_down and old_k >= cfg.overbought and old_d >= cfg.overbought
                        and k <= old_k and d <= old_d and k <= cfg.overbought
                    )
                self._prior = k,d
        else:
            self._prior = None
        self._prior_cross_up = cross_up

        enter = (ema_buy or stoch_buy) and not self._active
        self._mid_seen = (not enter and self._mid_seen) or in_mid
        if enter:
            self._active = True
            self.stop_level = close*(1-cfg.signal_stop_pct/100)
        below_stop = self.stop_level is not None and close < self.stop_level
        exit_long = self._active and not enter and (
            below_stop or ((ema_sell or stoch_sell) and self._mid_seen)
        )
        if exit_long:
            self._active = self._mid_seen = False
            self.stop_level = None
        return enter, exit_long


class StochasticVolumeEmaLong(Strategy):
    def __init__(self, config: StochasticVolumeEmaLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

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
        enter, exit_signal = self._signal.update(price, float(bar.open), float(bar.high), float(bar.low), float(bar.volume))
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            exit_signal or any(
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
                    if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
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
            self._submit_entry(price)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if self._exit_latched and order is not None and order.is_reduce_only:
            # 终结的拒单释放平仓门闩，下根按真实剩余仓位重试。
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
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
        self._signal = StochVolumeState(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False

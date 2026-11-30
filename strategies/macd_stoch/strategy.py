from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, PositionSide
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

STRATEGY_SLUG = "macd-stoch"


class MacdStochConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length_1: PositiveInt
    stoch_length_2: PositiveInt
    stoch_length_3: PositiveInt
    stoch_length_4: PositiveInt
    stoch_smoothing: PositiveInt
    d_length: PositiveInt
    composite_length: PositiveInt
    macd_fast_length: PositiveInt
    macd_slow_length: PositiveInt
    macd_signal_length: PositiveInt
    use_simple_oscillator: bool
    use_simple_signal: bool
    hist_delta_1: PositiveInt
    hist_delta_2: PositiveInt
    hist_delta_3: PositiveInt
    hist_delta_4: PositiveInt
    hist_delta_5: PositiveInt
    hist_delta_6: PositiveInt
    hist_sign_lookback: PositiveInt
    source_long_stop_pct: float
    source_short_stop_pct: float
    source_long_target_pct: float
    source_short_target_pct: float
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

class SmoothedValue:
    """SMA 收满有效样本才返回；EMA 以首个有效样本初始化。"""

    def __init__(self, length: int, *, simple: bool = True) -> None:
        self._samples: deque[float] = deque(maxlen=length)
        self._ema = None if simple else Ema(length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            if self._ema is not None:
                return self._ema.update(value)
            self._samples.append(value)
        if self._ema is not None:
            return self._ema.value
        return sum(self._samples) / len(self._samples) if len(self._samples) == self._samples.maxlen else None


class Stochastic:
    def __init__(self, length: int, smooth: int) -> None:
        self._ranges: deque[tuple[float, float]] = deque(maxlen=length)
        self._mean = SmoothedValue(smooth)

    def update(self, close: float, high: float, low: float) -> float | None:
        self._ranges.append((high, low))
        if len(self._ranges) < self._ranges.maxlen:
            return None
        top = max(high for high, _ in self._ranges)
        bottom = min(low for _, low in self._ranges)
        return self._mean.update((close - bottom) * 100 / (top - bottom) if top > bottom else None)


class MacdStochSignal:
    """逐根更新四尺度随机值和 MACD 记忆，按源代码先后更新多空开仓门闩。"""

    def __init__(self, config: MacdStochConfig) -> None:
        self._config = config
        lengths = (config.stoch_length_1, config.stoch_length_2, config.stoch_length_3, config.stoch_length_4)
        self._stochs = tuple(Stochastic(length, config.stoch_smoothing * multiplier)
                             for length, multiplier in zip(lengths, (1, 3, 9, 27)))
        self._d = SmoothedValue(config.d_length)
        self._composite = SmoothedValue(config.composite_length)
        self._macd_fast = SmoothedValue(config.macd_fast_length, simple=config.use_simple_oscillator)
        self._macd_slow = SmoothedValue(config.macd_slow_length, simple=config.use_simple_oscillator)
        self._macd_signal = SmoothedValue(config.macd_signal_length, simple=config.use_simple_signal)
        self._lags = (config.hist_delta_1, config.hist_delta_2, config.hist_delta_3,
                      config.hist_delta_4, config.hist_delta_5, config.hist_delta_6)
        self._history: deque[float | None] = deque(maxlen=max(*self._lags, config.hist_sign_lookback) + 1)
        self._long_ready = self._short_ready = False
        self.previous_volume: float | None = None
        self.composite: float | None = None
        self.histogram: float | None = None

    def update(self, close: float, high: float, low: float, volume: float, average: float | None) -> tuple[int, bool, bool]:
        k = [oscillator.update(close, high, low) for oscillator in self._stochs]
        d = self._d.update(k[0])
        previous_composite = self.composite
        combined = sum(v * w for v, w in zip(k, (1,3,9,18))) / 31 if all(v is not None for v in k) else None
        self.composite = self._composite.update(combined)
        fast, slow = self._macd_fast.update(close), self._macd_slow.update(close)
        spread = fast - slow if fast is not None and slow is not None else None
        signal_line = self._macd_signal.update(spread)
        self.histogram = spread - signal_line if spread is not None and signal_line is not None else None
        self._history.append(self.histogram)
        differences = [self._difference(lag) for lag in self._lags]
        rise = all(diff is not None and diff >= 0 for diff in differences)
        fall = all(diff is not None and diff <= 0 for diff in differences)
        lag = self._config.hist_sign_lookback
        lag_hist = self._history[-1-lag] if len(self._history) > lag else None
        increased_volume = self.previous_volume is not None and volume > self.previous_volume
        self.previous_volume = volume

        if rise:
            self._short_ready = False
        if fall:
            self._long_ready = True
        oversold, overbought = d is not None and d < 20, d is not None and d > 80
        now = self.composite
        can_compare = now is not None and previous_composite is not None
        enter_long = (lag_hist is not None and lag_hist < 0 and rise and oversold and increased_volume
                      and self._long_ready and can_compare and previous_composite < now < 80)
        if enter_long:
            self._long_ready = False
        long_loss = (average is not None and close < average * (1 - self._config.source_long_stop_pct / 100)
                     or can_compare and now < 20 < previous_composite)
        if overbought or long_loss:
            self._long_ready = True
        long_profit = average is not None and close > average * (1 + self._config.source_long_target_pct / 100)

        enter_short = (lag_hist is not None and lag_hist > 0 and fall and overbought and increased_volume
                       and self._short_ready and can_compare and 20 < now < previous_composite)
        if enter_short:
            self._short_ready = False
        if oversold:
            self._short_ready = True
        short_loss = (average is not None and close > average * (1 + self._config.source_short_stop_pct / 100)
                      or can_compare and previous_composite < 80 < now)
        # 源空头止损分支为比较表达式，未更改门闩。
        short_profit = average is not None and close < average * (1 - self._config.source_short_target_pct / 100)
        direction = int(enter_long) - int(enter_short)
        return direction, overbought or long_loss or long_profit, oversold or short_loss or short_profit

    def _difference(self, lag: int) -> float | None:
        if self.histogram is None or len(self._history) <= lag:
            return None
        previous = self._history[-1-lag]
        return self.histogram - previous if previous is not None else None


class MacdStoch(Strategy):
    def __init__(self, config: MacdStochConfig) -> None:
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
        self._last_price = price
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id) if allow_orders else []
        average = float(positions[0].avg_px_open) if positions else None
        direction, close_long, close_short = self._signal.update(price, float(bar.high), float(bar.low), float(bar.volume), average)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        instrument_id = self.config.instrument_id
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if stop_hit:
            self._blocked_direction = direction
            self._exit_latched = True
            self._reversal = None
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions and not self._exit_latched:
            position = positions[0]
            long_position = position.side == PositionSide.LONG
            opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
            exit_signal = close_long if long_position else close_short
            if opposing or exit_signal:
                self._exit_latched = True
                self._reversal = side if opposing else None
                self._reversal_ts = bar.ts_event
        if self._exit_latched:
            if self._reversal is not None and bar.ts_event - self._reversal_ts > self.config.bar_type.spec.timedelta.value:
                self._reversal = None
            if working or inflight:
                # 部分成交后先撤未成交入场，终结后根据真实仓位提交只减仓订单。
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
            self._clear_exit()

        if positions or working or inflight:
            return
        if side is not None:
            self._blocked_direction = direction
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._reversal is None:
            return
        instrument_id = self.config.instrument_id
        if (
            self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return
        side = self._reversal
        self._reversal = None
        self._clear_exit()
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._submit_entry(self._last_price, side)

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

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

    def _submit_entry(self, price: float, side: OrderSide) -> None:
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
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = MacdStochSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()

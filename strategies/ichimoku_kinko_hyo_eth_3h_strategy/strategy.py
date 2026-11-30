# 原始逻辑作者：tobuno。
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

STRATEGY_SLUG = "ichimoku-kinko-hyo-eth-3h-strategy"


class DisplacedCloudMomentumStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_length: PositiveInt
    kijun_length: PositiveInt
    span_b_length: PositiveInt
    momentum_offset: PositiveInt
    cloud_offset: PositiveInt
    volatility_length: PositiveInt
    minimum_body_volatility: PositiveFloat
    rsi_length: PositiveInt
    long_enabled: bool
    short_enabled: bool
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class DisplacedCloudSignal:
    def __init__(self, config: DisplacedCloudMomentumStrategyConfig) -> None:
        self.settings = config
        self.ranges = tuple(deque(maxlen=n) for n in (
            config.tenkan_length, config.kijun_length, config.span_b_length,
        ))
        self.clouds = deque(maxlen=config.cloud_offset)
        self.prices = deque(maxlen=config.momentum_offset)
        self.bodies = deque(maxlen=config.volatility_length)
        self.previous_close: float | None = None
        self.average_gain = self.average_loss = 0.0
        self.count = 0
        self.rs: float | None = None
        self.rsi: float | None = None
        self.levels: tuple[float, float] | None = None

    def update(self, high: float, low: float, opening: float, close: float) -> tuple[int, bool, bool]:
        """返回（入场方向，禁用空头时平多，禁用多头时平空）。"""
        if not isfinite(opening) or opening <= 0:
            return 0, False, False
        settings = self.settings
        self.prices.append(close)
        self.bodies.append(abs(close - opening) / ((close + opening) / 2) * 100)
        mids = []
        for window in self.ranges:
            window.append((high, low))
            mids.append((max(h for h, _ in window) + min(l for _, l in window)) / 2
                        if len(window) == window.maxlen else None)
        tenkan, kijun, span_b = mids
        span_a = (tenkan + kijun) / 2 if tenkan is not None and kijun is not None else None
        self.clouds.append((span_a, span_b))
        self._update_strength(close)
        if len(self.clouds) != self.clouds.maxlen or len(self.prices) != self.prices.maxlen:
            return 0, False, False
        old_a, old_b = self.clouds[0]
        if old_a is None or old_b is None or tenkan is None or kijun is None or self.rs is None:
            return 0, False, False
        cloud_low, cloud_high = sorted((old_a, old_b))
        self.levels = (cloud_low, cloud_high)
        high_volatility = (
            len(self.bodies) == self.bodies.maxlen
            and sum(self.bodies) / len(self.bodies) > settings.minimum_body_volatility
        )
        bullish = high_volatility and tenkan > kijun and close > self.prices[0] and close > cloud_high and self.rs > 1
        # 源空头比较的是未映射到 0–100 的 RS，而非 RSI。
        bearish = high_volatility and tenkan < kijun and close < self.prices[0] and close < cloud_low and self.rs < 50
        side = 1 if bullish and settings.long_enabled else -1 if bearish and settings.short_enabled else 0
        return side, bearish and not settings.short_enabled, bullish and not settings.long_enabled

    def _update_strength(self, close: float) -> None:
        previous = self.previous_close
        self.previous_close = close
        change = 0.0 if previous is None else close - previous
        gain, loss = max(change, 0.0), max(-change, 0.0)
        length = self.settings.rsi_length
        if self.count < length:
            self.count += 1
            self.average_gain += gain / length
            self.average_loss += loss / length
        else:
            self.average_gain = (self.average_gain * (length - 1) + gain) / length
            self.average_loss = (self.average_loss * (length - 1) + loss) / length
        self.rs = self.rsi = None
        if self.count == length and self.average_loss > 0:
            self.rs = self.average_gain / self.average_loss
            self.rsi = 100 - 100 / (1 + self.rs)


class DisplacedCloudMomentumStrategy(Strategy):
    def __init__(self, config: DisplacedCloudMomentumStrategyConfig) -> None:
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
        direction, close_long, close_short = self._signal.update(float(bar.high), float(bar.low), float(bar.open), price)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if stop_hit:
            self._blocked_direction = direction
            self._exit_latched = True
            self._reversal = None
        if self._exit_latched:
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

        # 前一根留下的反手只在该次平仓事件中消费，下一根不追单。
        self._reversal = None
        if working or inflight:
            return
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions:
            for position in positions:
                long_position = position.side == PositionSide.LONG
                opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
                exit_signal = close_long if long_position else close_short
                if opposing or exit_signal:
                    # 同根退出与反向入场合并为实际平仓，归零后才能消费反向意图。
                    self._reversal = side if opposing else None
                    self.close_position(position, reduce_only=True)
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
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._submit_entry(self._last_price, side)

    def _clear_exit(self) -> None:
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

    def _submit_entry(self, price: float, side: OrderSide) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 原始定量为固定基础资产单位。将其折成共享函数的名义额倍率，
            # 超过当前权益上限时由共享定量拒绝，保留原单位而不静默截断。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = (
                float(self.config.entry_base_quantity) * price / budget if budget > 0 else 1.0
            )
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
        self._signal = DisplacedCloudSignal(self.config)
        self._last_bar_ns = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()

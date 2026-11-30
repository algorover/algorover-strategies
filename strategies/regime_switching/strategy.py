from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "regime-switching"


TREND_UP = "TREND_UP"
TREND_DOWN = "TREND_DOWN"
RANGE = "RANGE"
NEUTRAL = "NEUTRAL"


def classify_regime(
    *,
    fast_ema: float,
    slow_ema: float,
    reference_price: float,
    trend_threshold_bps: float,
    range_threshold_bps: float,
) -> str:
    """根据快慢 EMA 的标准化距离识别趋势、震荡或过渡状态。"""
    if min(fast_ema, slow_ema, reference_price) <= 0.0:
        return NEUTRAL
    spread_bps = abs(fast_ema - slow_ema) / reference_price * 10_000.0
    if spread_bps >= trend_threshold_bps:
        return TREND_UP if fast_ema > slow_ema else TREND_DOWN
    if spread_bps <= range_threshold_bps:
        return RANGE
    return NEUTRAL


def range_bands(closes: tuple[float, ...], entry_z: float) -> tuple[float, float, float] | None:
    """返回震荡子策略使用的均值、下轨和上轨；样本不足或零波动时返回空。"""
    if len(closes) < 2 or min(closes) <= 0.0:
        return None
    mean = fmean(closes)
    deviation = pstdev(closes)
    if deviation <= 0.0:
        return None
    return mean, mean - entry_z * deviation, mean + entry_z * deviation


def entry_signal(
    *,
    regime: str,
    close: float,
    breakout_high: float,
    breakout_low: float,
    range_lower: float,
    range_upper: float,
    enable_trend: bool,
    enable_range: bool,
    allow_long: bool,
    allow_short: bool,
) -> tuple[str, str] | None:
    """返回 ``(方向, 子策略)``，例如 ``("LONG", "TREND")``。"""
    if close <= 0.0:
        return None
    if enable_trend and regime == TREND_UP and allow_long and close > breakout_high:
        return "LONG", "TREND"
    if enable_trend and regime == TREND_DOWN and allow_short and close < breakout_low:
        return "SHORT", "TREND"
    if enable_range and regime == RANGE and allow_long and close <= range_lower:
        return "LONG", "RANGE"
    if enable_range and regime == RANGE and allow_short and close >= range_upper:
        return "SHORT", "RANGE"
    return None


def should_exit(
    *,
    close: float,
    entry: float,
    is_long: bool,
    position_mode: str | None,
    regime: str,
    fast_ema: float,
    range_mean: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    hold_bars: int,
    max_hold_bars: int,
) -> bool:
    """统一处理风险退出，以及趋势/震荡子策略各自的状态退出。"""
    if min(close, entry) <= 0.0:
        return False
    stop_ratio = stop_loss_pct / 100.0
    target_ratio = take_profit_pct / 100.0
    if is_long:
        stop_hit = close <= entry * (1.0 - stop_ratio)
        target_hit = close >= entry * (1.0 + target_ratio)
    else:
        stop_hit = close >= entry * (1.0 + stop_ratio)
        target_hit = close <= entry * (1.0 - target_ratio)
    if stop_hit or target_hit or hold_bars >= max_hold_bars:
        return True

    # 状态切换后不继续沿用旧子策略；趋势仓还要求价格保持在快 EMA 同侧。
    if position_mode == "TREND":
        expected_regime = TREND_UP if is_long else TREND_DOWN
        crossed_fast = close < fast_ema if is_long else close > fast_ema
        return regime != expected_regime or crossed_fast
    if position_mode == "RANGE":
        reverted = close >= range_mean if is_long else close <= range_mean
        return regime != RANGE or reverted
    return False


class RegimeSwitchingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """趋势突破与震荡均值回归切换策略配置。"""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    fast_ema_period: PositiveInt = 50
    slow_ema_period: PositiveInt = 200
    trend_threshold_bps: PositiveFloat = 75.0
    range_threshold_bps: PositiveFloat = 30.0
    breakout_period: PositiveInt = 20
    range_period: PositiveInt = 20
    range_entry_z: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    max_hold_bars: PositiveInt = 72
    cooldown_bars: PositiveInt = 3
    enable_trend: bool = True
    enable_range: bool = True
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RegimeSwitching(Strategy):
    """按市场状态在趋势突破与震荡均值回归之间切换。

    信号只使用当前 K 线开始前已经形成的 EMA、突破区间和统计区间，
    当前完成 K 线仅负责确认突破或偏离，避免把当前价格重复写入信号阈值。

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    free-balance ``notional_fraction``). The existing stop/take-profit/max-hold and
    regime exits use the actual ``avg_px_open`` (restart-safe); a net position without a
    strategy position record is closed. Exits latch (cancel open orders, keep closing
    reduce-only) until actually flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: RegimeSwitchingConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self._validate_warmup()

        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._highs: deque[float] = deque(maxlen=config.breakout_period)
        self._lows: deque[float] = deque(maxlen=config.breakout_period)
        self._closes: deque[float] = deque(maxlen=config.range_period)
        self._entry_reference = 0.0
        self._position_mode: str | None = None
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period 必须小于 slow_ema_period")
        if self.config.range_threshold_bps >= self.config.trend_threshold_bps:
            raise ValueError("range_threshold_bps 必须小于 trend_threshold_bps")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not self.config.enable_trend and not self.config.enable_range:
            raise ValueError("enable_trend 与 enable_range 至少启用一个")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long 与 allow_short 至少启用一个")

    def _validate_warmup(self) -> None:
        required_bars = max(
            self.config.slow_ema_period,
            self.config.breakout_period,
            self.config.range_period,
        )
        required = self.signal_bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days 仅提供 {available}，至少需要 {required}")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        prior_ready = self._indicators_ready()
        prior_fast = self.fast_ema.value
        prior_slow = self.slow_ema.value
        breakout_high = max(self._highs) if self._highs else 0.0
        breakout_low = min(self._lows) if self._lows else 0.0
        bands = range_bands(tuple(self._closes), float(self.config.range_entry_z))
        self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unrecorded = in_position and self._average_entry_price() is None
        if self._exit_pending or unrecorded:
            # Net position without a strategy record cannot be protected: close it.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not prior_ready or bands is None or self._has_pending_orders():
            return

        close = bar.close.as_double()
        range_mean, range_lower, range_upper = bands
        regime = classify_regime(
            fast_ema=prior_fast,
            slow_ema=prior_slow,
            reference_price=close,
            trend_threshold_bps=float(self.config.trend_threshold_bps),
            range_threshold_bps=float(self.config.range_threshold_bps),
        )
        if is_long or is_short:
            self._hold_bars += 1
            if should_exit(
                close=close,
                entry=self._average_entry_price() or 0.0,
                is_long=is_long,
                position_mode=self._position_mode,
                regime=regime,
                fast_ema=prior_fast,
                range_mean=range_mean,
                stop_loss_pct=float(self.config.stop_loss_pct),
                take_profit_pct=float(self.config.take_profit_pct),
                hold_bars=self._hold_bars,
                max_hold_bars=self.config.max_hold_bars,
            ):
                self._latch_exit(True)
                self._cooldown_remaining = self.config.cooldown_bars
            return

        self._reset_flat_state()
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return
        signal = entry_signal(
            regime=regime,
            close=close,
            breakout_high=breakout_high,
            breakout_low=breakout_low,
            range_lower=range_lower,
            range_upper=range_upper,
            enable_trend=self.config.enable_trend,
            enable_range=self.config.enable_range,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if signal is None:
            return
        direction, mode = signal
        self._enter(OrderSide.BUY if direction == "LONG" else OrderSide.SELL, close, mode)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(close)

    def _indicators_ready(self) -> bool:
        return (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and len(self._highs) == self.config.breakout_period
            and len(self._lows) == self.config.breakout_period
            and len(self._closes) == self.config.range_period
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, mode: str) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = price
        self._position_mode = mode
        self._hold_bars = 0
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _reset_flat_state(self) -> None:
        if self._hold_bars > 0 or self._position_mode is not None:
            self._entry_reference = 0.0
            self._position_mode = None
            self._hold_bars = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._entry_reference = 0.0
        self._position_mode = None
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False

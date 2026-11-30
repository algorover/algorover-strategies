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

STRATEGY_SLUG = "fenix-wyckoff-squeeze-btc-30m"


class FenixSqueezeConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tci_length: PositiveInt
    tci_smooth: PositiveInt
    money_rsi_length: PositiveInt
    regression_length: PositiveInt
    band_length: PositiveInt
    band_multiple: float
    channel_multiple: float
    squeeze_lookback: PositiveInt
    trend_length: PositiveInt
    hull_length: PositiveInt
    atr_length: PositiveInt
    atr_stop_multiple: float
    atr_target_multiple: float
    max_hold_bars: PositiveInt
    risk_fraction: float
    exit_slope_bars: PositiveInt
    rank_length: PositiveInt
    rank_low: float
    rank_high: float
    use_adx: bool
    adx_length: PositiveInt
    adx_threshold: float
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


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close



class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        self.plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.plus_di + self.minus_di
        dx = abs(self.plus_di - self.minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


def _weighted(values: deque[float]) -> float:
    return 2 * sum(weight * value for weight, value in enumerate(values, 1)) / (len(values) * (len(values) + 1))


class SqueezeSignal:
    """返回方向、风险 ATR 和双方振荡器退出意图，窗口按已收根线递推。"""

    def __init__(self, cfg: FenixSqueezeConfig) -> None:
        self.cfg = cfg
        self._src = self._wt = self._wt_edge = self._hull = None
        self._center, self._deviation, self._tci = Ema(cfg.tci_length), Ema(cfg.tci_length), Ema(cfg.tci_smooth)
        self._rsi = WilderRsi(cfg.money_rsi_length)
        self._flow_up = deque(maxlen=cfg.money_rsi_length)
        self._flow_down = deque(maxlen=cfg.money_rsi_length)
        self._wt_sma = deque(maxlen=6)
        self._regression = deque(maxlen=cfg.regression_length)
        self._up_run = self._down_run = 0
        self._trend = Ema(cfg.trend_length * 4)
        self._closes = deque(maxlen=cfg.band_length)
        self._band_atr = WilderAtr(cfg.band_length)
        self._squeeze = deque(maxlen=cfg.squeeze_lookback)
        self._hull_half = deque(maxlen=cfg.hull_length // 2)
        self._hull_full = deque(maxlen=cfg.hull_length)
        self._hull_raw = deque(maxlen=max(int(cfg.hull_length ** 0.5), 2))
        self._vol_atr, self._atr = WilderAtr(14), WilderAtr(cfg.atr_length)
        self._rank = deque(maxlen=cfg.rank_length)
        self._adx = _DmiAdx(cfg.adx_length, cfg.adx_length)

    def update(self, high: float, low: float, close: float, volume: float) -> tuple[int, float | None, bool, bool]:
        cfg = self.cfg
        self._atr.update(high, low, close)
        self._adx.update(high, low, close)
        trend = self._trend.update(close)
        squeeze = self._update_squeeze(high, low, close)
        rank = self._update_rank(high, low, close)
        hull = self._update_hull(close)
        oscillator, exit_long, exit_short = self._update_oscillator((high + low + close) / 3, volume)
        regime = not cfg.use_adx or (self._adx.initialized and self._adx.adx >= cfg.adx_threshold)
        trade = squeeze and rank is not None and cfg.rank_low <= rank <= cfg.rank_high and regime
        long = trade and close > trend and hull > 0 and oscillator > 0
        short = trade and close < trend and hull < 0 and oscillator < 0
        return int(long) - int(short), self._atr.value, exit_long, exit_short

    def _update_squeeze(self, high: float, low: float, close: float) -> bool:
        self._closes.append(close)
        self._band_atr.update(high, low, close)
        if len(self._closes) != self._closes.maxlen or self._band_atr.value is None:
            self._squeeze.append(False)
            return False
        mean = sum(self._closes) / len(self._closes)
        deviation = (sum((price - mean) ** 2 for price in self._closes) / len(self._closes)) ** 0.5
        band, channel = self.cfg.band_multiple * deviation, self.cfg.channel_multiple * self._band_atr.value
        fired = band > channel and len(self._squeeze) == self._squeeze.maxlen and any(self._squeeze)
        self._squeeze.append(band < channel)
        return fired

    def _update_rank(self, high: float, low: float, close: float) -> float | None:
        self._vol_atr.update(high, low, close)
        atr = self._vol_atr.value
        if atr is None:
            return None
        self._rank.append(atr)
        if len(self._rank) != self._rank.maxlen:
            return None
        return 100 * sum(previous <= atr for previous in self._rank) / len(self._rank)

    def _update_hull(self, close: float) -> int:
        self._hull_half.append(close)
        self._hull_full.append(close)
        if len(self._hull_full) != self._hull_full.maxlen:
            return 0
        self._hull_raw.append(2 * _weighted(self._hull_half) - _weighted(self._hull_full))
        if len(self._hull_raw) != self._hull_raw.maxlen:
            return 0
        old, self._hull = self._hull, _weighted(self._hull_raw)
        return 0 if old is None else int(self._hull > old) - int(self._hull < old)

    def _update_oscillator(self, src: float, volume: float) -> tuple[int, bool, bool]:
        center = self._center.update(src)
        dev = self._deviation.update(abs(src - center))
        tci = self._tci.update((src - center) / max(dev, 1e-6) / 0.025) + 50
        previous, self._src = self._src, src
        self._flow_up.append(src * volume if previous is not None and src > previous else 0)
        self._flow_down.append(src * volume if previous is not None and src < previous else 0)
        rsi = self._rsi.update(src)
        if rsi is None:
            return 0, False, False
        mf = 100 - 100 / (1 + sum(self._flow_up) / max(sum(self._flow_down), 1e-6))
        old, self._wt = self._wt, (tci + mf + rsi) / 3
        self._wt_sma.append(self._wt)
        self._regression.append(self._wt)
        up = old is not None and self._wt > old
        down = old is not None and self._wt < old
        self._up_run = self._up_run + 1 if up else 0
        self._down_run = self._down_run + 1 if down else 0
        if len(self._wt_sma) == self._wt_sma.maxlen:
            old_edge, self._wt_edge = self._wt_edge, self._wt - sum(self._wt_sma) / len(self._wt_sma)
        else:
            old_edge = None
        exit_long = self._down_run >= self.cfg.exit_slope_bars or (
            old_edge is not None and old_edge >= 0 > self._wt_edge
        )
        exit_short = self._up_run >= self.cfg.exit_slope_bars or (
            old_edge is not None and old_edge <= 0 < self._wt_edge
        )
        if self._wt_edge is None or len(self._regression) != self._regression.maxlen:
            return 0, exit_long, exit_short
        n = len(self._regression)
        xbar = (n - 1) / 2
        slope_numerator = sum((index - xbar) * value for index, value in enumerate(self._regression))
        lsma = sum(self._regression) / n + 6 * slope_numerator / (n * (n + 1))
        bull = self._wt_edge > 0 and up and lsma > 50
        bear = self._wt_edge < 0 and down and lsma < 50
        return int(bull) - int(bear), exit_long, exit_short


class FenixSqueeze(Strategy):
    def __init__(self, config: FenixSqueezeConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.hull_length < 2 or config.bar_type.spec.timedelta.value != 1_800_000_000_000:
            raise ValueError("Use thirty-minute bars and a Hull length of at least two")
        if not 0 <= config.rank_low <= config.rank_high <= 100:
            raise ValueError("Invalid ATR percentile bounds")
        if not all(isfinite(value) and value > 0 for value in (config.atr_stop_multiple, config.atr_target_multiple, config.band_multiple, config.channel_multiple, config.risk_fraction)):
            raise ValueError("Risk and band parameters must be positive and finite")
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
        volume = float(bar.volume)
        if not isfinite(volume) or volume < 0:
            return
        direction, atr, exit_long, exit_short = self._signal.update(float(bar.high), float(bar.low), price, volume)
        if not allow_orders or self.instrument is None:
            return
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        positions = self.cache.positions_open(**filters)
        working = self.cache.orders_open(**filters)
        inflight = self.cache.orders_inflight(**filters)
        position = positions[0] if positions else None
        if position is not None:
            self._bars_held += 1
            if self._stop_hit(position, price) or self._source_exit(position, price, exit_long, exit_short):
                self._exit_latched = True
        if self._exit_latched:
            for order in working:
                if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
            if working or inflight:
                return
            if position is not None:
                if not self._close_requested:
                    self._close_requested = True
                    self.close_position(position, reduce_only=True)
                return
            self._clear_exit()
        if position is None and not working and not inflight and direction and atr is not None:
            # 原脚本在信号根线锁定 ATR 和目标。部分成交不重算原始锚点。
            self._bars_held = 0
            self._entry_atr = atr
            self._trail = price - direction * atr * self.config.atr_stop_multiple
            self._target = price + direction * atr * self.config.atr_target_multiple
            self._submit_entry(price, OrderSide.BUY if direction > 0 else OrderSide.SELL)

    def _source_exit(self, position, price: float, exit_long: bool, exit_short: bool) -> bool:
        if self._entry_atr is None:
            return False
        side = 1 if position.side == PositionSide.LONG else -1
        proposed = price - side * self._entry_atr * self.config.atr_stop_multiple
        if side * (proposed - self._trail) > 0:
            self._trail = proposed
        return (
            side * (price - self._trail) <= 0 or side * (price - self._target) >= 0
            or self._bars_held >= self.config.max_hold_bars or (exit_long if side > 0 else exit_short)
        )

    def on_order_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only:
                self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            self.on_order_rejected(event)

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._entry_atr = None
            self._bars_held = 0

    def on_save(self) -> dict[str, bytes]:
        if self._entry_atr is None:
            return {}
        return {"anchors": f"{self._entry_atr} {self._trail} {self._target} {self._bars_held}".encode("ascii")}

    def on_load(self, state: dict[str, bytes]) -> None:
        if "anchors" not in state:
            return
        atr, trail, target, held = state["anchors"].decode("ascii").split()
        self._entry_atr, self._trail, self._target = float(atr), float(trail), float(target)
        self._bars_held = int(held)
        if not all(isfinite(value) for value in (self._entry_atr, self._trail, self._target)) or self._entry_atr < 0 or self._bars_held < 0:
            raise ValueError("Invalid saved trade anchors")

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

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
            # 源名义金额为权益乘风险比例；由共享定量拒绝超额意图。
            stop_fraction = max((self._entry_atr or 0) * self.config.atr_stop_multiple / price, 0.001)
            source_fraction = min(self.config.risk_fraction / stop_fraction, 2.0)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=source_fraction / float(self.config.leverage),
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
        self._signal = SqueezeSignal(self.config)
        self._last_bar_ns = -1
        self._entry_atr: float | None = None
        self._trail = self._target = 0.0
        self._bars_held = 0
        self._exit_latched = self._close_requested = False
        self._cancel_requested = set()

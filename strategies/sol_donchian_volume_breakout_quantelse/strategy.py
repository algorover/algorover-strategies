"""Generated source template for QuantElse technical strategy migrations.

The publisher copies this file into each strategy package so every package is
self-contained.  It intentionally evaluates a bounded set of OHLCV rules and
never executes arbitrary source supplied by a Catalog record.
"""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Any

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _sma(values: list[float], period: int) -> float:
    if len(values) < period:
        return 0.0
    return sum(values[-period:]) / period


def _ema(values: list[float], period: int) -> float:
    if len(values) < period:
        return 0.0
    result = sum(values[:period]) / period
    alpha = 2.0 / (period + 1.0)
    for value in values[period:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def _rsi(values: list[float], period: int) -> float:
    if len(values) < period + 1:
        return 50.0
    gains = [max(values[i] - values[i - 1], 0.0) for i in range(1, len(values))]
    losses = [max(values[i - 1] - values[i], 0.0) for i in range(1, len(values))]
    gain = _sma(gains, period)
    loss = _sma(losses, period)
    if loss == 0.0:
        return 100.0 if gain else 50.0
    return 100.0 - (100.0 / (1.0 + gain / loss))


def _stddev(values: list[float], period: int) -> float:
    window = values[-period:]
    if len(window) < period:
        return 0.0
    mean = sum(window) / period
    return sqrt(sum((value - mean) ** 2 for value in window) / period)


def _atr(bars: list[Bar], period: int) -> float:
    if len(bars) < period + 1:
        return 0.0
    true_ranges = []
    for previous, current in zip(bars[-period - 1 : -1], bars[-period:]):
        high, low = current.high.as_double(), current.low.as_double()
        prev_close = previous.close.as_double()
        true_ranges.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    return sum(true_ranges) / len(true_ranges)


def _signal(rule: dict[str, Any], closes: list[float], volumes: list[float], bars: list[Bar]) -> float:
    kind = str(rule.get("kind", "trend"))
    params = rule.get("parameters") or {}
    fast = int(params.get("fast_period", 20))
    slow = int(params.get("slow_period", 50))
    period = int(params.get("period", params.get("rsi_period", params.get("lookback", 20))))
    period = max(2, period)
    close = closes[-1]
    if kind == "ema_trend":
        fast_value, slow_value = _ema(closes, fast), _ema(closes, slow)
        return 1.0 if fast_value and fast_value > slow_value and close > fast_value else -1.0 if slow_value and fast_value < slow_value and close < fast_value else 0.0
    if kind == "macd_rsi_swing":
        macd = _ema(closes, fast) - _ema(closes, slow)
        signal = _ema([_ema(closes[:i], fast) - _ema(closes[:i], slow) for i in range(1, len(closes) + 1)], int(params.get("signal_period", 9)))
        rsi = _rsi(closes, int(params.get("rsi_period", 14)))
        return 1.0 if macd > signal and rsi < float(params.get("rsi_high", 70)) else -1.0 if macd < signal and rsi > float(params.get("rsi_low", 30)) else 0.0
    if kind in {"donchian_breakout", "atr_channel_breakout"}:
        lookback = int(params.get("lookback", 20))
        high, low = max(closes[-lookback:]), min(closes[-lookback:])
        volume_ok = volumes[-1] >= _sma(volumes, int(params.get("volume_period", 20))) * float(params.get("volume_multiplier", 1.0))
        return 1.0 if close >= high and volume_ok else -1.0 if close <= low and volume_ok else 0.0
    if kind in {"ema_pullback", "bounded_trend"}:
        fast_value, slow_value = _ema(closes, fast), _ema(closes, slow)
        distance = float(params.get("pullback_pct", 0.02))
        return 1.0 if fast_value > slow_value and abs(close - fast_value) / max(fast_value, 1e-12) <= distance and close >= fast_value else -1.0 if fast_value < slow_value and abs(close - fast_value) / max(fast_value, 1e-12) <= distance and close <= fast_value else 0.0
    if kind in {"bollinger_swing", "adaptive_grid", "grid"}:
        center = _sma(closes, int(params.get("lookback", 20)))
        width = float(params.get("band_pct", params.get("width", 0.02)))
        deviation = _stddev(closes, int(params.get("lookback", 20))) * float(params.get("stddev", 2.0))
        lower, upper = center * (1.0 - width) - deviation, center * (1.0 + width) + deviation
        return 1.0 if center and close < lower else -1.0 if center and close > upper else 0.0
    if kind in {"rsi_recovery", "mean_reversion"}:
        rsi = _rsi(closes, int(params.get("rsi_period", 14)))
        low, high = float(params.get("rsi_low", 30)), float(params.get("rsi_high", 70))
        return 1.0 if rsi <= low else -1.0 if rsi >= high else 0.0
    if kind in {"volume_confirmation", "roc_volume"}:
        lookback = int(params.get("roc_period", 12))
        roc = close / closes[-lookback - 1] - 1.0 if len(closes) > lookback else 0.0
        volume_ok = volumes[-1] >= _sma(volumes, int(params.get("volume_period", 20))) * float(params.get("volume_multiplier", 1.0))
        threshold = float(params.get("roc_threshold", 0.0))
        return 1.0 if volume_ok and roc > threshold else -1.0 if volume_ok and roc < -threshold else 0.0
    if kind == "vwma_trend":
        fast_values = closes[-fast:], volumes[-fast:]
        slow_values = closes[-slow:], volumes[-slow:]
        fast_vwma = sum(p * v for p, v in zip(*fast_values)) / max(sum(fast_values[1]), 1e-12) if len(fast_values[0]) == fast else 0.0
        slow_vwma = sum(p * v for p, v in zip(*slow_values)) / max(sum(slow_values[1]), 1e-12) if len(slow_values[0]) == slow else 0.0
        return 1.0 if fast_vwma > slow_vwma and close > fast_vwma else -1.0 if fast_vwma < slow_vwma and close < fast_vwma else 0.0
    if kind in {"supertrend", "supertrend_monitor", "trend_regime_veto", "volatility_veto"}:
        atr = _atr(bars, int(params.get("atr_period", 14)))
        limit = float(params.get("max_atr_pct", 0.06))
        if kind in {"volatility_veto", "trend_regime_veto"}:
            return 0.0 if atr / max(close, 1e-12) >= limit else 1.0
        return 1.0 if close > _sma(closes, slow) + atr * float(params.get("multiplier", 3.0)) else -1.0 if close < _sma(closes, slow) - atr * float(params.get("multiplier", 3.0)) else 0.0
    if kind in {"chan_stroke", "chan_center"}:
        lookback = max(7, int(params.get("lookback", 30)))
        high, low = max(closes[-lookback:]), min(closes[-lookback:])
        midpoint = (high + low) / 2.0
        return 1.0 if close > midpoint and close >= high * (1.0 - float(params.get("min_stroke_pct", 0.015))) else -1.0 if close < midpoint and close <= low * (1.0 + float(params.get("min_stroke_pct", 0.015))) else 0.0
    if kind in {"roc_volume_momentum", "squeeze_impulse", "sharpe_guard"}:
        lookback = int(params.get("roc_period", params.get("lookback", 20)))
        roc = close / closes[-lookback - 1] - 1.0 if len(closes) > lookback else 0.0
        return 1.0 if roc > float(params.get("roc_threshold", 0.01)) else -1.0 if roc < -float(params.get("roc_threshold", 0.01)) else 0.0
    return 0.0


STRATEGY_SLUG = "sol-donchian-volume-breakout-quantelse"


class SolDonchianVolumeBreakoutQuantelseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rules: list[dict[str, Any]] = []
    combination_mode: str = "weighted_average"
    signal_threshold: PositiveFloat = 0.05
    deadband: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    cooldown_bars: PositiveInt = 4
    warmup_days: PositiveInt = 120
    reverse_signals: bool = False


class SolDonchianVolumeBreakoutQuantelse(Strategy):
    def __init__(self, config: SolDonchianVolumeBreakoutQuantelseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction or config.max_total_exposure_fraction > 1:
            raise ValueError("order fraction exceeds the strategy exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=5000)
        self._cooldown = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        if self._exit_pending:
            if self._latch_exit():
                return
        if self._stop_hit(bar):
            self._latch_exit()
            return
        if len(self._bars) < 50 or self._has_pending():
            return
        self._deferred_entry = None
        if self._cooldown:
            self._cooldown -= 1
            return
        closes = [item.close.as_double() for item in self._bars]
        volumes = [item.volume.as_double() for item in self._bars]
        signals = [_signal(rule, closes, volumes, list(self._bars)) for rule in self.config.rules]
        vetoed = any(rule.get("role") == "veto" and value <= 0.0 for rule, value in zip(self.config.rules, signals))
        confirmations = [value for rule, value in zip(self.config.rules, signals) if rule.get("role") == "confirmation" and value]
        alphas = [(value, float(rule.get("weight", 1.0))) for rule, value in zip(self.config.rules, signals) if rule.get("role", "alpha") == "alpha" and value]
        mode = str(self.config.combination_mode).lower()
        if alphas:
            weighted = sum(value * weight for value, weight in alphas) / sum(weight for _, weight in alphas)
            if mode in {"quorum", "min_agreement", "majority_vote"}:
                threshold = max(float(self.config.signal_threshold), 0.5)
                agreement = sum(weight for value, weight in alphas if value > 0) if weighted > 0 else sum(weight for value, weight in alphas if value < 0)
                total = sum(weight for _, weight in alphas)
                signal = (1.0 if weighted > 0 else -1.0) if total and agreement / total >= threshold else 0.0
            else:
                signal = weighted
        else:
            signal = 0.0
        if confirmations and signal and any(value * signal < 0 for value in confirmations):
            signal = 0.0
        if vetoed or abs(signal) < float(self.config.deadband):
            signal = 0.0
        if self.config.reverse_signals:
            signal = -signal
        long_position = self.portfolio.is_net_long(self.config.instrument_id)
        short_position = self.portfolio.is_net_short(self.config.instrument_id)
        if signal > 0 and not long_position:
            if short_position:
                self._deferred_entry = (OrderSide.BUY, closes[-1])
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.BUY, closes[-1])
        elif signal < 0 and not short_position:
            if long_position:
                self._deferred_entry = (OrderSide.SELL, closes[-1])
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.SELL, closes[-1])
        elif signal == 0 and (long_position or short_position):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._cooldown = int(self.config.cooldown_bars) if signal == 0 else 0

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self) -> bool:
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, bar: Bar) -> bool:
        long_position = self.portfolio.is_net_long(self.config.instrument_id)
        short_position = self.portfolio.is_net_short(self.config.instrument_id)
        if not (long_position or short_position):
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long_position:
            return bar.low.as_double() * 100 <= entry * (100 - pct)
        return bar.high.as_double() * 100 >= entry * (100 + pct)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if not self._exit_pending and self._is_flat() and not self._has_pending():
            self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        if self.instrument is None:
            return
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _qty(self, price: float):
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._cooldown = 0
        self._exit_pending = False
        self._deferred_entry = None

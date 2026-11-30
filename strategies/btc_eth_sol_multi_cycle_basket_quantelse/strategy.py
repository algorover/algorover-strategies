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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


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


class BtcEthSolMultiCycleBasketQuantelseConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rules: list[dict[str, Any]] = []
    combination_mode: str = "weighted_average"
    signal_threshold: PositiveFloat = 0.05
    deadband: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 12.0
    cooldown_bars: PositiveInt = 4
    warmup_days: PositiveInt = 120
    reverse_signals: bool = False


class BtcEthSolMultiCycleBasketQuantelse(Strategy):
    def __init__(self, config: BtcEthSolMultiCycleBasketQuantelseConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=5000)
        self._cooldown = 0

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._loss_exit_hit(bar.close.as_double(), is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if len(self._bars) < 50 or self._has_pending():
            return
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
        long_position = is_long
        short_position = is_short
        if signal > 0 and not long_position:
            if short_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, closes[-1])
        elif signal < 0 and not short_position:
            if long_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, closes[-1])
        elif signal == 0 and (long_position or short_position):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._cooldown = int(self.config.cooldown_bars) if signal == 0 else 0

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _qty(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-eth-sol-multi-cycle-basket-quantelse",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="btc-eth-sol-multi-cycle-basket-quantelse",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, price: float, *, is_long: bool, is_short: bool) -> bool:
        entry_price = self._average_entry()
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and price <= entry_price * (1.0 - stop_fraction)) or (
            is_short and price >= entry_price * (1.0 + stop_fraction)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._cooldown = 0

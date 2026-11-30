from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Any

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kite"


def _bar_close(bar: Bar) -> float:
    return bar.close.as_double()


def _bar_high(bar: Bar) -> float:
    return bar.high.as_double()


def _bar_low(bar: Bar) -> float:
    return bar.low.as_double()


def _rsi(closes: list[float], period: int) -> float | None:
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    window = deltas[-period:]
    gains = sum(delta for delta in window if delta > 0) / period
    losses = sum(-delta for delta in window if delta < 0) / period
    if losses == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


def _rsi_series(closes: list[float], period: int) -> list[float | None]:
    return [_rsi(closes[: index + 1], period) if index >= period else None for index in range(len(closes))]


def _fractal_swings(bars: list[Bar], wing: int) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    for index in range(wing, len(bars) - wing):
        high = _bar_high(bars[index])
        low = _bar_low(bars[index])
        if all(high > _bar_high(bars[index - offset]) for offset in range(1, wing + 1)) and all(
            high > _bar_high(bars[index + offset]) for offset in range(1, wing + 1)
        ):
            highs.append((index, high))
        if all(low < _bar_low(bars[index - offset]) for offset in range(1, wing + 1)) and all(
            low < _bar_low(bars[index + offset]) for offset in range(1, wing + 1)
        ):
            lows.append((index, low))
    return highs, lows


def _detect_bos(bars: list[Bar], wing: int) -> dict[str, Any] | None:
    if len(bars) < 2 * wing + 3:
        return None
    highs, lows = _fractal_swings(bars, wing)
    last_close = _bar_close(bars[-1])
    bull = bear = None
    if highs:
        swing_index, swing_high = highs[-1]
        prior_lows = [item for item in lows if item[0] < swing_index]
        if last_close > swing_high and prior_lows:
            leg_low = min(prior_lows, key=lambda item: item[1])[1]
            bull = {
                "dir": "LONG",
                "leg_low": leg_low,
                "leg_high": max(swing_high, last_close),
                "break_i": swing_index,
            }
    if lows:
        swing_index, swing_low = lows[-1]
        prior_highs = [item for item in highs if item[0] < swing_index]
        if last_close < swing_low and prior_highs:
            leg_high = max(prior_highs, key=lambda item: item[1])[1]
            bear = {
                "dir": "SHORT",
                "leg_low": min(swing_low, last_close),
                "leg_high": leg_high,
                "break_i": swing_index,
            }
    if bull and bear:
        return bull if bull["break_i"] >= bear["break_i"] else bear
    return bull or bear


def _fib_zone(
    bos: dict[str, Any],
    entry_ratio: float,
    stop_ratio: float,
) -> dict[str, Any] | None:
    leg_low = bos["leg_low"]
    leg_high = bos["leg_high"]
    span = leg_high - leg_low
    if span <= 0:
        return None
    if bos["dir"] == "LONG":
        entry = leg_high - entry_ratio * span
        stop = leg_high - stop_ratio * span
        risk = entry - stop
        targets = [round(entry + multiplier * risk, 8) for multiplier in (1, 2, 3)]
    else:
        entry = leg_low + entry_ratio * span
        stop = leg_low + stop_ratio * span
        risk = stop - entry
        targets = [round(entry - multiplier * risk, 8) for multiplier in (1, 2, 3)]
    if risk <= 0:
        return None
    return {
        "entry": entry,
        "stop": stop,
        "risk": risk,
        "targets": targets,
        "risk_pct": round(risk / entry * 100.0, 4) if entry > 0 else 0.0,
    }


def _in_entry_zone(price: float, zone: dict[str, Any], direction: str, band_pct: float) -> bool:
    if price <= 0:
        return False
    band = band_pct / 100.0
    if direction == "LONG":
        return zone["stop"] < price <= zone["entry"] * (1.0 + band)
    return zone["entry"] * (1.0 - band) <= price < zone["stop"]


def _divergence(bars: list[Bar], direction: str, rsi_period: int, div_lookback: int) -> bool:
    if len(bars) < div_lookback + rsi_period or div_lookback < 4:
        return False
    segment = bars[-div_lookback:]
    closes = [_bar_close(bar) for bar in bars]
    rsi_values = _rsi_series(closes, rsi_period)[-div_lookback:]
    half = div_lookback // 2
    first_half = range(0, half)
    second_half = range(half, div_lookback)

    def _pick(indices: range, price_fn, want_min: bool) -> tuple[int, float, float] | None:
        values = [
            (index, price_fn(segment[index]), rsi_values[index])
            for index in indices
            if rsi_values[index] is not None
        ]
        if not values:
            return None
        return (min if want_min else max)(values, key=lambda item: item[1])

    if direction == "LONG":
        first = _pick(first_half, _bar_low, True)
        second = _pick(second_half, _bar_low, True)
        return bool(first and second and second[1] < first[1] and second[2] > first[2])
    first = _pick(first_half, _bar_high, False)
    second = _pick(second_half, _bar_high, False)
    return bool(first and second and second[1] > first[1] and second[2] < first[2])


def _smc_thesis(
    htf_bars: list[Bar],
    ltf_bars: list[Bar],
    *,
    fractal_wing: int,
    entry_fib: float,
    stop_fib: float,
    entry_band_pct: float,
    rsi_period: int,
    div_lookback: int,
    require_divergence: bool,
    strong_risk_pct: float,
) -> dict[str, Any] | None:
    bos = _detect_bos(htf_bars, fractal_wing)
    if not bos:
        return None
    zone = _fib_zone(bos, entry_fib, stop_fib)
    if not zone:
        return None
    price = _bar_close(ltf_bars[-1])
    if not _in_entry_zone(price, zone, bos["dir"], entry_band_pct):
        return None
    has_div = _divergence(ltf_bars, bos["dir"], rsi_period, div_lookback)
    if require_divergence and not has_div:
        return None
    score = 4 + (1 if has_div else 0) + (1 if zone["risk_pct"] >= strong_risk_pct else 0)
    return {
        "direction": bos["dir"],
        "score": max(0, score),
        "entry": zone["entry"],
        "stop": zone["stop"],
        "targets": zone["targets"],
        "risk": zone["risk"],
        "risk_pct": zone["risk_pct"],
        "divergence": has_div,
        "bos": bos,
    }


class KiteConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """ICT/SMC market-structure + divergence strategy ported from Senpi Kite."""

    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    fractal_wing: PositiveInt = 1
    entry_fib: PositiveFloat = 0.618
    stop_fib: PositiveFloat = 0.786
    entry_band_pct: PositiveFloat = 0.3
    rsi_period: PositiveInt = 14
    div_lookback: PositiveInt = 20
    require_divergence: bool = True
    strong_risk_pct: PositiveFloat = 1.0
    min_score: PositiveFloat = 4.0
    allow_short: bool = False
    warmup_days: PositiveInt = 30
    recent_signal_ttl_hours: PositiveFloat = 4.0
    hard_timeout_hours: PositiveFloat = 120.0
    use_structural_stop: bool = True
    stop_loss_roe_pct: PositiveFloat = 12.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.432


class Kite(Strategy):
    """Market-structure swing strategy: 4-hour BOS, 15-minute 0.618 retracement + RSI divergence.

    Ported from Senpi Kite. Uses higher-timeframe break-of-structure, then waits for price to
    retrace into the 0.618 fib zone on 15-minute bars with RSI divergence confirmation.
    Exits on structural stop (0.786), opposite BOS, or a step-up profit lock ladder.

    Strategy Refactor V3: the source ``notional_fraction`` 0.36 of account balance maps
    to ``order_fraction`` 0.36 at venue leverage 1; every opening goes through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. The percent
    stop ``stop_loss_roe_pct`` is measured from the actual average fill; after a restart
    without entry state only that stop is rebuilt from the actual average entry, and a
    position without a strategy position record is closed. Every exit latches: cancel
    open orders and keep closing reduce-only until flat with nothing pending, with no
    entry on that path.
    """

    _HTF_MINUTES = 240

    def __init__(self, config: KiteConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_roe_pct < 100:
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        history = max(config.div_lookback + config.rsi_period + 10, 200)
        self._ltf_bars: deque[Bar] = deque(maxlen=history)
        self._htf_bars: deque[Bar] = deque(maxlen=200)
        self._htf_bucket: list[Bar] = []
        self._htf_bucket_key: int | None = None
        self._active_thesis: dict[str, Any] | None = None
        self._entry_stop: float | None = None
        self._entry_risk: float | None = None
        self._entry_targets: list[float] = []
        self._trailing_stop: float | None = None
        self._entry_ts_ns: int | None = None
        self._last_signal_ts_ns: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def _is_ltf_bar(self, bar: Bar) -> bool:
        return bar.bar_type == self.config.bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_ltf_bar(data):
            self._process_ltf_bar(data, manage_position=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or not self._is_ltf_bar(bar):
            return
        self._process_ltf_bar(bar, manage_position=True)

    def _process_ltf_bar(self, bar: Bar, *, manage_position: bool) -> None:
        self._ltf_bars.append(bar)
        htf_closed = self._accumulate_htf(bar)
        if htf_closed:
            self._refresh_thesis()

        if not manage_position:
            return

        close = _bar_close(bar)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if self._exit_pending:
            if self._continue_exit(in_position):
                return
            in_position = False
        if not in_position:
            self._maybe_enter(close, bar.ts_event)
            return
        self._manage_open_position(close, bar.ts_event)

    def _continue_exit(self, in_position: bool) -> bool:
        """Keep closing until actually flat with nothing pending; True while in progress."""
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _htf_period_key(self, ts_event: int) -> int:
        period_ns = self._HTF_MINUTES * 60 * 1_000_000_000
        return ts_event // period_ns

    def _finalize_htf_bucket(self, bucket: list[Bar]) -> Bar:
        template = bucket[-1]
        high = max(bar.high for bar in bucket)
        low = min(bar.low for bar in bucket)
        volume = bucket[0].volume
        for bar in bucket[1:]:
            volume = volume + bar.volume
        return Bar(
            bar_type=template.bar_type,
            open=bucket[0].open,
            high=high,
            low=low,
            close=template.close,
            volume=volume,
            ts_event=template.ts_event,
            ts_init=template.ts_init,
        )

    def _accumulate_htf(self, bar: Bar) -> bool:
        bucket_key = self._htf_period_key(bar.ts_event)
        if self._htf_bucket_key is None:
            self._htf_bucket_key = bucket_key
            self._htf_bucket = [bar]
            return False

        if bucket_key == self._htf_bucket_key:
            self._htf_bucket.append(bar)
            return False

        closed = self._finalize_htf_bucket(self._htf_bucket)
        self._htf_bars.append(closed)
        self._htf_bucket_key = bucket_key
        self._htf_bucket = [bar]
        return True

    def _refresh_thesis(self) -> None:
        if len(self._htf_bars) < 2 * self.config.fractal_wing + 3 or len(self._ltf_bars) < 5:
            self._active_thesis = None
            return
        self._active_thesis = _smc_thesis(
            list(self._htf_bars),
            list(self._ltf_bars),
            fractal_wing=self.config.fractal_wing,
            entry_fib=self.config.entry_fib,
            stop_fib=self.config.stop_fib,
            entry_band_pct=self.config.entry_band_pct,
            rsi_period=self.config.rsi_period,
            div_lookback=self.config.div_lookback,
            require_divergence=self.config.require_divergence,
            strong_risk_pct=self.config.strong_risk_pct,
        )

    def _maybe_enter(self, price: float, ts_event: int) -> None:
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        ttl_ns = int(self.config.recent_signal_ttl_hours * 3600 * 1_000_000_000)
        if self._last_signal_ts_ns is not None and ts_event - self._last_signal_ts_ns < ttl_ns:
            return

        self._refresh_thesis()
        thesis = self._active_thesis
        if thesis is None or thesis["score"] < self.config.min_score:
            return

        direction = thesis["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return
        if direction == "LONG":
            self._enter(OrderSide.BUY, price, thesis)
        else:
            self._enter(OrderSide.SELL, price, thesis)

    def _enter(self, side: OrderSide, price: float, thesis: dict[str, Any]) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_stop = thesis["stop"]
        self._entry_risk = thesis["risk"]
        self._entry_targets = list(thesis["targets"])
        self._trailing_stop = thesis["stop"]
        self._entry_ts_ns = self.clock.timestamp_ns()
        self._last_signal_ts_ns = self.clock.timestamp_ns()

    def _manage_open_position(self, price: float, ts_event: int) -> None:
        if self._entry_stop is None or self._entry_risk is None:
            # No entry state (for example after a restart): rebuild only the percent stop
            # from the actual average entry, or close when no strategy position exists.
            average_entry = self._average_entry_price()
            if average_entry is None or average_entry <= 0:
                self._close_position("unknown_entry_state")
                return
            if self.portfolio.is_net_long(self.config.instrument_id):
                roe_pct = (price - average_entry) / average_entry * 100.0
            else:
                roe_pct = (average_entry - price) / average_entry * 100.0
            if roe_pct <= -self.config.stop_loss_roe_pct:
                self._close_position("roe_stop")
            return

        timeout_ns = int(self.config.hard_timeout_hours * 3600 * 1_000_000_000)
        if self._entry_ts_ns is not None and ts_event - self._entry_ts_ns >= timeout_ns:
            self._close_position("hard_timeout")
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            average_entry = self._average_entry_price()
            if average_entry is not None and average_entry > 0:
                roe_pct = (price - average_entry) / average_entry * 100.0
                if roe_pct <= -self.config.stop_loss_roe_pct:
                    self._close_position("roe_stop")
                    return
            stop = self._trailing_stop if self._trailing_stop is not None else self._entry_stop
            if self.config.use_structural_stop and stop is not None and price <= stop:
                self._close_position("structural_stop")
                return
            self._update_long_trailing(price)
        elif self.portfolio.is_net_short(self.config.instrument_id):
            average_entry = self._average_entry_price()
            if average_entry is not None and average_entry > 0:
                roe_pct = (average_entry - price) / average_entry * 100.0
                if roe_pct <= -self.config.stop_loss_roe_pct:
                    self._close_position("roe_stop")
                    return
            stop = self._trailing_stop if self._trailing_stop is not None else self._entry_stop
            if self.config.use_structural_stop and stop is not None and price >= stop:
                self._close_position("structural_stop")
                return
            self._update_short_trailing(price)

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _update_long_trailing(self, price: float) -> None:
        assert self._entry_risk is not None and self._entry_stop is not None
        if not self._entry_targets:
            return
        entry = self._entry_targets[0] - self._entry_risk
        risk = self._entry_risk
        if price >= self._entry_targets[0] and self._trailing_stop is not None and self._trailing_stop < entry:
            self._trailing_stop = entry
        if len(self._entry_targets) > 1 and price >= self._entry_targets[1]:
            candidate = entry + 0.5 * risk
            if self._trailing_stop is None or candidate > self._trailing_stop:
                self._trailing_stop = candidate
        if len(self._entry_targets) > 2 and price >= self._entry_targets[2]:
            candidate = entry + 1.5 * risk
            if self._trailing_stop is None or candidate > self._trailing_stop:
                self._trailing_stop = candidate

    def _update_short_trailing(self, price: float) -> None:
        assert self._entry_risk is not None and self._entry_stop is not None
        if not self._entry_targets:
            return
        entry = self._entry_targets[0] + self._entry_risk
        risk = self._entry_risk
        if price <= self._entry_targets[0] and self._trailing_stop is not None and self._trailing_stop > entry:
            self._trailing_stop = entry
        if len(self._entry_targets) > 1 and price <= self._entry_targets[1]:
            candidate = entry - 0.5 * risk
            if self._trailing_stop is None or candidate < self._trailing_stop:
                self._trailing_stop = candidate
        if len(self._entry_targets) > 2 and price <= self._entry_targets[2]:
            candidate = entry - 1.5 * risk
            if self._trailing_stop is None or candidate < self._trailing_stop:
                self._trailing_stop = candidate

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing position: {reason}")
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_stop = None
        self._entry_risk = None
        self._entry_targets = []
        self._trailing_stop = None
        self._entry_ts_ns = None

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ltf_bars.clear()
        self._htf_bars.clear()
        self._htf_bucket.clear()
        self._htf_bucket_key = None
        self._active_thesis = None
        self._entry_stop = None
        self._entry_risk = None
        self._entry_targets = []
        self._trailing_stop = None
        self._entry_ts_ns = None
        self._last_signal_ts_ns = None
        self._exit_pending = False

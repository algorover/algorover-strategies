from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _parse_hhmm(value: str) -> int | None:
    try:
        hour, minute = str(value).strip().split(":")
        hour_i, minute_i = int(hour), int(minute)
    except (ValueError, AttributeError):
        return None
    if not (0 <= hour_i < 24 and 0 <= minute_i < 60):
        return None
    return hour_i * 60 + minute_i


def _session_phase(
    minute_of_day: int,
    opens_hhmm: tuple[str, ...],
    pre_open_minutes: int,
) -> tuple[str, int | None, int | None]:
    if not opens_hhmm:
        return "idle", None, None
    span = max(1, pre_open_minutes)
    best: tuple[int, int] | None = None
    for raw in opens_hhmm:
        open_minute = _parse_hhmm(raw)
        if open_minute is None:
            continue
        delta = (open_minute - minute_of_day) % 1440
        if 0 < delta <= span and (best is None or delta < best[1]):
            best = (open_minute, delta)
    if best is None:
        return "idle", None, None
    return "pre_open", best[0], best[1]


def _window_drift_pct(closes: list[float], bars: int) -> float:
    if len(closes) < bars + 1 or bars < 1:
        return 0.0
    start = closes[-(bars + 1)]
    end = closes[-1]
    if start <= 0:
        return 0.0
    return (end - start) / start * 100.0


def _volume_expansion(volumes: list[float], bars: int, baseline_bars: int) -> float:
    need = bars + baseline_bars
    if len(volumes) < need or bars < 1 or baseline_bars < 1:
        return 0.0
    recent = volumes[-bars:]
    base = volumes[-need:-bars]
    base_mean = sum(base) / len(base)
    if base_mean <= 0:
        return 0.0
    return (sum(recent) / len(recent)) / base_mean


def _prior_range_position(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    window_bars: int,
    prior_bars: int,
) -> float | None:
    need = window_bars + prior_bars
    if len(closes) < need or prior_bars < 2:
        return None
    prior_highs = highs[-need:-window_bars] if window_bars > 0 else highs[-prior_bars:]
    prior_lows = lows[-need:-window_bars] if window_bars > 0 else lows[-prior_bars:]
    hi = max(prior_highs)
    lo = min(prior_lows)
    if hi <= lo:
        return None
    last = closes[-1]
    return max(0.0, min(1.0, (last - lo) / (hi - lo)))


def _trend_structure(bars: deque[Bar], lookback: int) -> str:
    if len(bars) < lookback:
        return "NEUTRAL"
    recent = list(bars)[-lookback:]
    highs = [bar.high.as_double() for bar in recent]
    lows = [bar.low.as_double() for bar in recent]
    higher_highs = sum(1 for index in range(1, len(highs)) if highs[index] > highs[index - 1])
    lower_lows = sum(1 for index in range(1, len(lows)) if lows[index] < lows[index - 1])
    threshold = (lookback - 1) * 0.6
    if higher_highs >= threshold:
        return "UP"
    if lower_lows >= threshold:
        return "DOWN"
    return "NEUTRAL"


class HenConfig(StrategyConfig, frozen=True):
    """Pre-open drift + volume + breakout momentum ported from Senpi Hen."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    session_opens_utc: tuple[str, ...] = ("00:00", "13:30")
    pre_open_minutes: PositiveInt = 45
    min_score: PositiveFloat = 5.0
    window_bars: PositiveInt = 3
    baseline_bars: PositiveInt = 16
    prior_range_bars: PositiveInt = 24
    min_drift_pct: PositiveFloat = 0.35
    min_volume_ratio: PositiveFloat = 1.15
    breakout_high_pct: PositiveFloat = 0.8
    breakout_low_pct: PositiveFloat = 0.2
    trend_lookback: PositiveInt = 6
    notional_fraction: PositiveFloat = 0.95
    allow_short: bool = True
    hard_timeout_minutes: PositiveInt = 480
    warmup_days: PositiveInt = 10


class Hen(Strategy):
    """Pre-open momentum strategy adapted from Senpi Hen for single-market ETHUSDT.

    During configured pre-open windows it scores drift, volume expansion, prior-range
    breakout, and 4-hour trend alignment. Positions exit on the opposite signal or
    after a session hard timeout.
    """

    def __init__(self, config: HenConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(config.trend_bar_spec)
        history = config.window_bars + config.baseline_bars + config.prior_range_bars + 2
        self._signal_closes: deque[float] = deque(maxlen=history)
        self._signal_highs: deque[float] = deque(maxlen=history)
        self._signal_lows: deque[float] = deque(maxlen=history)
        self._signal_volumes: deque[float] = deque(maxlen=history)
        self._trend_bars: deque[Bar] = deque(maxlen=config.trend_lookback)
        self._session_fired: set[str] = set()
        self._entry_ts: datetime | None = None

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated_types: list[BarType] = []
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            aggregated_types.append(self.composite_bar_type)
            self.subscribe_bars(self.composite_bar_type)

        if self.trend_composite_bar_type is None:
            self.request_bars(self.trend_bar_type, start=start)
            self.subscribe_bars(self.trend_bar_type)
        elif self.trend_composite_bar_type not in aggregated_types:
            aggregated_types.append(self.trend_composite_bar_type)
            self.subscribe_bars(self.trend_composite_bar_type)

        if aggregated_types:
            self.request_aggregated_bars(aggregated_types, start=start)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def _is_trend_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite_bar_type is not None and bar.bar_type == self.trend_composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._update_history(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._update_history(bar)
        if not self._history_ready():
            return

        if self._maybe_timeout_exit(bar):
            return

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        thesis = self._build_thesis(bar)
        if thesis is None:
            return

        direction = thesis["direction"]
        score = thesis["score"]

        if self.portfolio.is_net_long(self.config.instrument_id):
            if direction == "SHORT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_ts = None
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if direction == "LONG":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_ts = None
            return

        if score < self.config.min_score:
            return
        if not self._in_pre_open_window(bar):
            return
        if not self._session_available(bar):
            return

        close = bar.close.as_double()
        if direction == "LONG":
            self._enter(OrderSide.BUY, close, bar)
        elif self.config.allow_short and direction == "SHORT":
            self._enter(OrderSide.SELL, close, bar)

    def _update_history(self, bar: Bar) -> None:
        if self._is_trend_bar(bar):
            self._trend_bars.append(bar)
            return
        if not self._is_signal_bar(bar):
            return

        self._signal_closes.append(bar.close.as_double())
        self._signal_highs.append(bar.high.as_double())
        self._signal_lows.append(bar.low.as_double())
        self._signal_volumes.append(bar.volume.as_double())

    def _history_ready(self) -> bool:
        need = self.config.window_bars + self.config.baseline_bars
        return len(self._signal_closes) >= need

    def _minute_of_day(self, bar: Bar) -> int:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.hour * 60 + ts.minute

    def _in_pre_open_window(self, bar: Bar) -> bool:
        phase, _, _ = _session_phase(
            self._minute_of_day(bar),
            self.config.session_opens_utc,
            self.config.pre_open_minutes,
        )
        return phase == "pre_open"

    def _session_key(self, bar: Bar) -> str | None:
        minute_of_day = self._minute_of_day(bar)
        phase, open_minute, _ = _session_phase(
            minute_of_day,
            self.config.session_opens_utc,
            self.config.pre_open_minutes,
        )
        if phase != "pre_open" or open_minute is None:
            return None
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        return f"{day.isoformat()}:{open_minute}"

    def _session_available(self, bar: Bar) -> bool:
        session_key = self._session_key(bar)
        if session_key is None:
            return False
        if session_key in self._session_fired:
            return False
        self._session_fired.add(session_key)
        return True

    def _build_thesis(self, bar: Bar) -> dict[str, object] | None:
        closes = list(self._signal_closes)
        highs = list(self._signal_highs)
        lows = list(self._signal_lows)
        volumes = list(self._signal_volumes)
        window_bars = self.config.window_bars
        baseline_bars = self.config.baseline_bars
        prior_bars = self.config.prior_range_bars

        if len(closes) < window_bars + baseline_bars:
            return None

        drift = _window_drift_pct(closes, window_bars)
        if abs(drift) < self.config.min_drift_pct:
            return None

        direction = "LONG" if drift > 0 else "SHORT"
        score = 3.0

        vol_ratio = _volume_expansion(volumes, window_bars, baseline_bars)
        if vol_ratio >= self.config.min_volume_ratio:
            score += 2.0

        pos = _prior_range_position(highs, lows, closes, window_bars, prior_bars)
        if pos is not None:
            if direction == "LONG" and pos >= self.config.breakout_high_pct:
                score += 2.0
            elif direction == "SHORT" and pos <= self.config.breakout_low_pct:
                score += 2.0

        trend = _trend_structure(self._trend_bars, self.config.trend_lookback)
        if (trend == "UP" and direction == "LONG") or (trend == "DOWN" and direction == "SHORT"):
            score += 1.0
        elif trend != "NEUTRAL":
            score -= 1.0

        return {
            "direction": direction,
            "score": max(0.0, score),
            "drift_pct": drift,
            "vol_ratio": vol_ratio,
            "range_pos": pos,
            "trend_4h": trend,
        }

    def _maybe_timeout_exit(self, bar: Bar) -> bool:
        if self._entry_ts is None:
            return False
        if self.portfolio.is_flat(self.config.instrument_id):
            self._entry_ts = None
            return False

        elapsed = bar.ts_event - int(self._entry_ts.timestamp() * 1_000_000_000)
        timeout_ns = self.config.hard_timeout_minutes * 60 * 1_000_000_000
        if elapsed < timeout_ns:
            return False

        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_ts = None
        return True

    def _enter(self, side: OrderSide, price: float, bar: Bar) -> None:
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
        self._entry_ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None

        equity = balance.as_double()
        multiplier = float(self.instrument.multiplier)
        raw_qty = equity * self.config.notional_fraction / (price * multiplier)
        try:
            return self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_qty}")
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.trend_composite_bar_type or self.trend_bar_type)

    def on_reset(self) -> None:
        self._signal_closes.clear()
        self._signal_highs.clear()
        self._signal_lows.clear()
        self._signal_volumes.clear()
        self._trend_bars.clear()
        self._session_fired.clear()
        self._entry_ts = None

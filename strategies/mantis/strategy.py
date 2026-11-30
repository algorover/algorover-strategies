from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pct_move(closes: list[float], lookback_bars: int) -> float | None:
    if len(closes) <= lookback_bars or lookback_bars < 1:
        return None
    start = closes[-(lookback_bars + 1)]
    end = closes[-1]
    if start <= 0:
        return None
    return (end - start) / start * 100.0


def _rolling_correlation(
    leader_moves: list[float],
    laggard_moves: list[float],
    window: int,
) -> float | None:
    if len(leader_moves) < window or len(laggard_moves) < window:
        return None
    xs = leader_moves[-window:]
    ys = laggard_moves[-window:]
    if len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0 or var_y <= 0:
        return None
    return cov / ((var_x**0.5) * (var_y**0.5))


def _volume_expansion(volumes: list[float], window_bars: int, baseline_bars: int) -> float:
    need = window_bars + baseline_bars
    if len(volumes) < need or window_bars < 1 or baseline_bars < 1:
        return 0.0
    recent = volumes[-window_bars:]
    base = volumes[-need:-window_bars]
    base_mean = sum(base) / len(base)
    if base_mean <= 0:
        return 0.0
    return (sum(recent) / len(recent)) / base_mean


def _direction_from_leader_move(leader_move_pct: float) -> str:
    return "LONG" if leader_move_pct >= 0 else "SHORT"


def _sizing_tier_for(
    confidence: float,
    tiers: tuple[tuple[float, float, int], ...],
) -> tuple[float, int]:
    for conf_min, margin_pct, leverage in tiers:
        if confidence >= conf_min:
            return margin_pct, leverage
    return tiers[-1][1], tiers[-1][2]


def _compute_confidence(
    gap_pct: float,
    follow_rate: float,
    volume_ratio: float,
    min_gap_pct: float,
) -> float:
    gap_score = min(1.0, abs(gap_pct) / max(min_gap_pct * 3.0, 1.0))
    volume_score = min(1.0, max(0.0, volume_ratio - 1.0))
    confidence = 0.55 * follow_rate + 0.30 * gap_score + 0.15 * volume_score
    return max(0.0, min(1.0, confidence))


class MantisConfig(StrategyConfig, frozen=True):
    """BTC-led ETH catchup hunter adapted from Senpi's Mantis Slipstream."""

    instrument_id: InstrumentId
    bar_type: BarType
    leader_instrument_id: InstrumentId
    leader_bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    move_lookback_bars: PositiveInt = 1
    correlation_window: PositiveInt = 30
    min_follow_rate: PositiveFloat = 0.85
    min_confidence: PositiveFloat = 0.75
    min_gap_pct: PositiveFloat = 1.5
    min_leader_move_pct: PositiveFloat = 2.0
    min_volume_ratio: PositiveFloat = 1.1
    max_leverage: PositiveInt = 8
    max_notional_fraction: PositiveFloat = 0.45
    recent_signal_ttl_seconds: PositiveInt = 240
    allow_short: bool = True
    phase1_max_loss_pct: PositiveFloat = 12.0
    phase2_trigger_pct: PositiveFloat = 5.0
    phase2_lock_pct: PositiveFloat = 30.0
    phase2_tight_trigger_pct: PositiveFloat = 25.0
    phase2_tight_lock_pct: PositiveFloat = 85.0
    hard_timeout_minutes: PositiveInt = 240
    warmup_days: PositiveInt = 14


class Mantis(Strategy):
    """Cross-asset lag catchup on ETH when BTC leads a 4-hour move.

    Senpi's Mantis reads pre-computed cross-asset flow scores from an MCP tool.
    This port approximates the thesis with BTC/ETH 4-hour bar data: when BTC moves
    materially and ETH lags behind with sufficient historical correlation, enter
    ETH in the leader's direction with conviction-scaled sizing. Smart-money
    rotation is replaced by volume expansion on ETH. Exits follow Senpi's Mantis
    DSL preset via a simplified trailing stop.
    """

    _SIZING_TIERS: tuple[tuple[float, float, int], ...] = (
        (0.92, 75.0, 8),
        (0.85, 50.0, 7),
        (0.75, 25.0, 5),
    )

    def __init__(self, config: MantisConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(
            config.instrument_id,
            config.bar_type,
            config.signal_bar_spec,
        )
        self.leader_signal_bar_type, self.leader_composite_bar_type = self._resolve_bar_type(
            config.leader_instrument_id,
            config.leader_bar_type,
            config.signal_bar_spec,
        )
        history_len = max(config.correlation_window, config.move_lookback_bars) + 4
        self._leader_closes: deque[float] = deque(maxlen=history_len)
        self._laggard_closes: deque[float] = deque(maxlen=history_len)
        self._laggard_volumes: deque[float] = deque(maxlen=history_len + 8)
        self._leader_moves: deque[float] = deque(maxlen=config.correlation_window)
        self._laggard_moves: deque[float] = deque(maxlen=config.correlation_window)
        self._signaled: dict[str, float] = {}
        self._entry_ts_ns: int | None = None
        self._peak_price: float | None = None
        self._leader_move_at_entry: float | None = None
        self._leader_closes_ready = False
        self._laggard_closes_ready = False

    def _resolve_bar_type(
        self,
        instrument_id: InstrumentId,
        base_bar_type: BarType,
        bar_spec: str,
    ) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{instrument_id}-{bar_spec}")
        if base_bar_type.spec.timedelta == requested.spec.timedelta:
            return requested, None

        source_spec = str(base_bar_type).removeprefix(f"{instrument_id}-")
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

        if self.leader_composite_bar_type is None:
            self.request_bars(self.leader_signal_bar_type, start=start)
            self.subscribe_bars(self.leader_signal_bar_type)
        elif self.leader_composite_bar_type not in aggregated_types:
            aggregated_types.append(self.leader_composite_bar_type)
            self.subscribe_bars(self.leader_composite_bar_type)

        if aggregated_types:
            self.request_aggregated_bars(aggregated_types, start=start)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def _is_leader_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.leader_signal_bar_type:
            return True
        return self.leader_composite_bar_type is not None and bar.bar_type == self.leader_composite_bar_type

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_leader_bar(data):
            self._update_leader(data)
        elif self._is_signal_bar(data):
            self._update_laggard(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_leader_bar(bar):
            self._update_leader(bar)
            return

        if not self._is_signal_bar(bar):
            return

        self._update_laggard(bar)
        if not self._history_ready():
            return

        now_ts = bar.ts_event / 1_000_000_000.0
        self._signaled = {
            key: ts for key, ts in self._signaled.items() if ts >= now_ts - self.config.recent_signal_ttl_seconds * 4
        }

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        if self._manage_position(close, bar.ts_event):
            return

        strike = self._evaluate_strike(now_ts)
        if strike is None:
            return

        direction = strike["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            if direction == "SHORT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if direction == "LONG":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._enter(side, close, bar.ts_event, strike)

    def _update_leader(self, bar: Bar) -> None:
        close = bar.close.as_double()
        prev = self._leader_closes[-1] if self._leader_closes else None
        self._leader_closes.append(close)
        if prev is not None and prev > 0:
            self._leader_moves.append((close - prev) / prev * 100.0)

    def _update_laggard(self, bar: Bar) -> None:
        close = bar.close.as_double()
        prev = self._laggard_closes[-1] if self._laggard_closes else None
        self._laggard_closes.append(close)
        self._laggard_volumes.append(bar.volume.as_double())
        if prev is not None and prev > 0:
            self._laggard_moves.append((close - prev) / prev * 100.0)

    def _history_ready(self) -> bool:
        need = max(self.config.correlation_window, self.config.move_lookback_bars) + 2
        return len(self._leader_closes) >= need and len(self._laggard_closes) >= need

    def _evaluate_strike(self, now_ts: float) -> dict[str, object] | None:
        leader_closes = list(self._leader_closes)
        laggard_closes = list(self._laggard_closes)
        leader_move = _pct_move(leader_closes, self.config.move_lookback_bars)
        laggard_move = _pct_move(laggard_closes, self.config.move_lookback_bars)
        if leader_move is None or laggard_move is None:
            return None
        if abs(leader_move) < self.config.min_leader_move_pct:
            return None

        gap_pct = leader_move - laggard_move
        if abs(gap_pct) < self.config.min_gap_pct:
            return None

        direction = _direction_from_leader_move(leader_move)
        if direction == "LONG" and gap_pct <= 0:
            return None
        if direction == "SHORT" and gap_pct >= 0:
            return None

        corr = _rolling_correlation(
            list(self._leader_moves),
            list(self._laggard_moves),
            self.config.correlation_window,
        )
        if corr is None:
            return None
        follow_rate = (corr + 1.0) / 2.0
        if follow_rate < self.config.min_follow_rate:
            return None

        volume_ratio = _volume_expansion(list(self._laggard_volumes), 2, 6)
        if volume_ratio < self.config.min_volume_ratio:
            return None

        confidence = _compute_confidence(
            gap_pct,
            follow_rate,
            volume_ratio,
            self.config.min_gap_pct,
        )
        if confidence < self.config.min_confidence:
            return None

        asset_key = str(self.config.instrument_id.symbol).split("-")[0].upper()
        if self._was_recently_signaled(asset_key, now_ts):
            return None

        margin_pct, leverage = _sizing_tier_for(confidence, self._SIZING_TIERS)
        leverage = min(leverage, self.config.max_leverage)
        return {
            "direction": direction,
            "confidence": confidence,
            "gap_pct": gap_pct,
            "leader_move_pct": leader_move,
            "margin_pct": margin_pct,
            "leverage": leverage,
        }

    def _was_recently_signaled(self, asset: str, now_ts: float) -> bool:
        last = self._signaled.get(asset.upper())
        if last is None:
            return False
        return (now_ts - last) < float(self.config.recent_signal_ttl_seconds)

    def _manage_position(self, close: float, ts_event: int) -> bool:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._entry_ts_ns = None
            self._peak_price = None
            self._leader_move_at_entry = None
            return False

        entry = self._average_entry_price()
        if entry is None:
            return False

        if self._entry_ts_ns is None:
            self._entry_ts_ns = ts_event
            self._peak_price = close
        else:
            if is_long:
                self._peak_price = max(self._peak_price or close, close)
            else:
                self._peak_price = min(self._peak_price or close, close)

        roe_pct = self._return_on_equity(entry, close, is_long)
        peak_roe_pct = self._return_on_equity(entry, self._peak_price or close, is_long)

        if self._entry_ts_ns is not None:
            elapsed_min = (ts_event - self._entry_ts_ns) / (60 * 1_000_000_000)
            if elapsed_min >= float(self.config.hard_timeout_minutes):
                self._close_position()
                return True

        if roe_pct <= -float(self.config.phase1_max_loss_pct):
            self._close_position()
            return True

        lock_pct = self._active_lock_pct(peak_roe_pct)
        if lock_pct is not None and peak_roe_pct > 0.0:
            floor_roe = peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position()
                return True

        leader_move = _pct_move(list(self._leader_closes), self.config.move_lookback_bars)
        if (
            leader_move is not None
            and self._leader_move_at_entry is not None
            and self._leader_reversed(self._leader_move_at_entry, leader_move, 1.0)
        ):
            self._close_position()
            return True

        return False

    def _leader_reversed(self, entry_move: float, current_move: float, veto_pct: float) -> bool:
        delta = current_move - entry_move
        if entry_move >= 0:
            return delta < -veto_pct
        return delta > veto_pct

    def _active_lock_pct(self, peak_roe_pct: float) -> float | None:
        if peak_roe_pct >= float(self.config.phase2_tight_trigger_pct):
            return float(self.config.phase2_tight_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_trigger_pct):
            return float(self.config.phase2_lock_pct)
        return None

    def _return_on_equity(self, entry: float, price: float, is_long: bool) -> float:
        if entry <= 0:
            return 0.0
        if is_long:
            return ((price - entry) / entry) * 100.0
        return ((entry - price) / entry) * 100.0

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_ts_ns = None
        self._peak_price = None
        self._leader_move_at_entry = None

    def _enter(self, side: OrderSide, price: float, ts_event: int, strike: dict[str, object]) -> None:
        assert self.instrument is not None
        margin_pct = float(strike["margin_pct"])
        leverage = int(strike["leverage"])
        quantity = self._position_quantity(price, margin_pct, leverage)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_ts_ns = ts_event
        self._peak_price = price
        self._leader_move_at_entry = float(strike["leader_move_pct"])
        asset_key = str(self.config.instrument_id.symbol).split("-")[0].upper()
        self._signaled[asset_key] = ts_event / 1_000_000_000.0

    def _position_quantity(self, price: float, margin_pct: float, leverage: int):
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
        fraction = min((margin_pct / 100.0) * leverage, float(self.config.max_notional_fraction))
        multiplier = float(self.instrument.multiplier)
        raw_qty = equity * fraction / (price * multiplier)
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
        if self.leader_composite_bar_type is not None:
            self.unsubscribe_bars(self.leader_composite_bar_type)
        else:
            self.unsubscribe_bars(self.leader_signal_bar_type)

    def on_reset(self) -> None:
        self._leader_closes.clear()
        self._laggard_closes.clear()
        self._laggard_volumes.clear()
        self._leader_moves.clear()
        self._laggard_moves.clear()
        self._signaled.clear()
        self._entry_ts_ns = None
        self._peak_price = None
        self._leader_move_at_entry = None

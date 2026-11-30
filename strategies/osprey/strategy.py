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

from strategies.osprey.scoring import build_thesis
from strategies.osprey.scoring import move_pct


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Osprey let-winners-run DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 90.0:
        return 88.0
    if peak_roe_pct >= 55.0:
        return 78.0
    if peak_roe_pct >= 35.0:
        return 65.0
    if peak_roe_pct >= 20.0:
        return 45.0
    if peak_roe_pct >= 10.0:
        return 0.0
    return None


def _trend_structure(lows: list[float], highs: list[float], lookback: int) -> str:
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL"
    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    ups = sum(1 for index in range(1, len(recent_lows)) if recent_lows[index] > recent_lows[index - 1])
    downs = sum(1 for index in range(1, len(recent_highs)) if recent_highs[index] < recent_highs[index - 1])
    total = lookback - 1
    if ups >= total * 0.6:
        return "BULLISH"
    if downs >= total * 0.6:
        return "BEARISH"
    return "NEUTRAL"


class OspreyConfig(StrategyConfig, frozen=True):
    """BTC-led ETH catch-up lag hunter adapted from Senpi Osprey (Tier B)."""

    instrument_id: InstrumentId
    bar_type: BarType
    leader_instrument_id: InstrumentId
    leader_bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    trend_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    proxy_beta: PositiveFloat = 1.0
    move_lookback_bars: PositiveInt = 4
    min_leader_move_pct: PositiveFloat = 2.0
    min_gap_pct: PositiveFloat = 2.0
    strong_gap_pct: PositiveFloat = 5.0
    min_score: PositiveFloat = 4.0
    margin_pct: PositiveFloat = 15.0
    leverage: PositiveInt = 4
    max_leverage: PositiveInt = 10
    max_notional_fraction: PositiveFloat = 0.45
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_seconds: PositiveInt = 5400
    max_entries_per_day: PositiveInt = 3
    use_4h_trend: bool = False
    trend_lookback: PositiveInt = 6
    allow_short: bool = True
    phase1_max_loss_pct: PositiveFloat = 18.0
    hard_timeout_hours: PositiveInt = 96
    warmup_days: PositiveInt = 14


class Osprey(Strategy):
    """Cross-asset lag catch-up on ETH when BTC leads a 1-hour move.

    Faithful port of Senpi's Osprey cross-venue lag thesis, simplified to a single
    traded leg on ETHUSDT perpetual while using BTCUSDT as the leader signal.
    Smart-money proxy bonuses and XYZ equity proxies are removed; 4-hour trend
    alignment replaces sparse SM reads. Exits follow Osprey's wide let-winners-run
    DSL preset with a 96-hour hard timeout.
    """

    def __init__(self, config: OspreyConfig) -> None:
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
        self.trend_bar_type, self.trend_composite_bar_type = self._resolve_bar_type(
            config.instrument_id,
            config.bar_type,
            config.trend_bar_spec,
        )
        history = max(config.move_lookback_bars, config.trend_lookback) + 12
        self._leader_closes: deque[float] = deque(maxlen=history)
        self._proxy_closes: deque[float] = deque(maxlen=history)
        self._proxy_volumes: deque[float] = deque(maxlen=history)
        self._trend_lows: deque[float] = deque(maxlen=history)
        self._trend_highs: deque[float] = deque(maxlen=history)
        self._signaled: dict[str, float] = {}
        self._last_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
        self._leader_move_at_entry: float | None = None

    def _resolve_bar_type(
        self,
        instrument_id: InstrumentId,
        base_bar_type: BarType,
        bar_spec: str,
    ) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{instrument_id}-{bar_spec}")
        if base_bar_type.spec.timedelta == requested.spec.timedelta:
            return base_bar_type, None

        source_spec = str(base_bar_type).removeprefix(f"{instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def _scoring_inputs(self) -> dict:
        return {
            "proxy_beta": self.config.proxy_beta,
            "move_lookback_bars": self.config.move_lookback_bars,
            "min_leader_move_pct": self.config.min_leader_move_pct,
            "min_gap_pct": self.config.min_gap_pct,
            "strong_gap_pct": self.config.strong_gap_pct,
        }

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

        if self.config.use_4h_trend:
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

    def _is_leader_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.leader_signal_bar_type:
            return True
        return self.leader_composite_bar_type is not None and bar.bar_type == self.leader_composite_bar_type

    def _is_trend_bar(self, bar: Bar) -> bool:
        if not self.config.use_4h_trend:
            return False
        if bar.bar_type == self.trend_bar_type:
            return True
        return self.trend_composite_bar_type is not None and bar.bar_type == self.trend_composite_bar_type

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_leader_bar(data):
            self._leader_closes.append(data.close.as_double())
        elif self._is_trend_bar(data):
            self._trend_lows.append(data.low.as_double())
            self._trend_highs.append(data.high.as_double())
        elif self._is_signal_bar(data):
            self._proxy_closes.append(data.close.as_double())
            self._proxy_volumes.append(data.volume.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_leader_bar(bar):
            self._leader_closes.append(bar.close.as_double())
            return

        if self._is_trend_bar(bar):
            self._trend_lows.append(bar.low.as_double())
            self._trend_highs.append(bar.high.as_double())
            return

        if not self._is_signal_bar(bar):
            return

        self._proxy_closes.append(bar.close.as_double())
        self._proxy_volumes.append(bar.volume.as_double())
        if len(self._leader_closes) <= self.config.move_lookback_bars:
            return
        if len(self._proxy_closes) <= self.config.move_lookback_bars:
            return

        now_ts = bar.ts_event / 1_000_000_000.0
        self._signaled = {
            key: ts
            for key, ts in self._signaled.items()
            if ts >= now_ts - self.config.recent_signal_ttl_seconds * 4
        }

        close = bar.close.as_double()
        if not self.portfolio.is_flat(self.config.instrument_id):
            self._manage_open_position(close, bar.ts_event)
            return

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if not self._can_enter(bar):
            return

        thesis = self._evaluate_thesis(now_ts)
        if thesis is None:
            return

        direction = thesis["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return

        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._enter(side, close, bar.ts_event, thesis)

    def _evaluate_thesis(self, now_ts: float) -> dict | None:
        leader_move = move_pct(list(self._leader_closes), self.config.move_lookback_bars)
        if leader_move is None:
            return None

        thesis = build_thesis(
            leader_move,
            list(self._proxy_closes),
            list(self._proxy_volumes),
            self._scoring_inputs(),
            sm=None,
        )
        if thesis is None or thesis["score"] < float(self.config.min_score):
            return None

        direction = thesis["direction"]
        if self.config.use_4h_trend and len(self._trend_lows) >= self.config.trend_lookback:
            trend = _trend_structure(
                list(self._trend_lows),
                list(self._trend_highs),
                self.config.trend_lookback,
            )
            if trend == "BULLISH" and direction == "SHORT":
                return None
            if trend == "BEARISH" and direction == "LONG":
                return None
            if trend != "NEUTRAL":
                thesis = dict(thesis)
                thesis["score"] = thesis["score"] + 1
                thesis["reasons"] = [*thesis["reasons"], f"4h_{trend.lower()}"]

        asset_key = str(self.config.instrument_id.symbol).split("-")[0].upper()
        if self._was_recently_signaled(asset_key, now_ts):
            return None

        return thesis

    def _was_recently_signaled(self, asset: str, now_ts: float) -> bool:
        last = self._signaled.get(asset.upper())
        if last is None:
            return False
        return (now_ts - last) < float(self.config.recent_signal_ttl_seconds)

    def _can_enter(self, bar: Bar) -> bool:
        day = self.clock.utc_now().strftime("%Y-%m-%d")
        if self._entry_day != day:
            self._entry_day = day
            self._entries_today = 0
        if self._entries_today >= self.config.max_entries_per_day:
            return False
        if self._last_entry_ns is None:
            return True
        cooldown_ns = int(self.config.cooldown_seconds) * 1_000_000_000
        return (bar.ts_event - self._last_entry_ns) >= cooldown_ns

    def _manage_open_position(self, close: float, ts_event: int) -> None:
        if self._entry_price is None or self._entry_side is None:
            if self.portfolio.is_flat(self.config.instrument_id):
                self._clear_entry_state()
            return

        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return

        roe_pct = self._position_roe_pct(close)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)

        if self._entry_ns is not None:
            held_hours = (ts_event - self._entry_ns) / 3_600_000_000_000
            if held_hours >= float(self.config.hard_timeout_hours):
                self._close_position("hard_timeout")
                return

        if roe_pct <= -float(self.config.phase1_max_loss_pct):
            self._close_position("stop_loss")
            return

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return

        leader_move = move_pct(list(self._leader_closes), self.config.move_lookback_bars)
        if (
            leader_move is not None
            and self._leader_move_at_entry is not None
            and self._leader_reversed(self._leader_move_at_entry, leader_move)
        ):
            self._close_position("leader_reversal")
            return

    def _leader_reversed(self, entry_move: float, current_move: float) -> bool:
        if entry_move >= 0:
            return current_move < 0
        return current_move > 0

    def _position_roe_pct(self, price: float) -> float:
        entry = self._average_entry_price()
        side = self._entry_side
        leverage = self._entry_leverage
        if entry is None or entry <= 0 or side is None:
            return 0.0
        move_pct = (price - entry) / entry * 100.0
        if side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * leverage

    def _average_entry_price(self) -> float | None:
        if self._entry_price is not None:
            return self._entry_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Osprey position: {reason}")
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_entry_state()

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0
        self._leader_move_at_entry = None

    def _enter(self, side: OrderSide, price: float, ts_event: int, thesis: dict) -> None:
        assert self.instrument is not None
        leverage = min(int(self.config.leverage), int(self.config.max_leverage))
        quantity = self._position_quantity(price, float(self.config.margin_pct), leverage)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_price = price
        self._entry_side = side
        self._entry_leverage = float(leverage)
        self._entry_ns = ts_event
        self._peak_roe_pct = 0.0
        self._leader_move_at_entry = float(thesis["leader_move_pct"])
        self._last_entry_ns = ts_event
        self._entries_today += 1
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
        for bar_type in (
            self.composite_bar_type,
            self.leader_composite_bar_type,
            self.trend_composite_bar_type,
            self.signal_bar_type,
            self.leader_signal_bar_type,
            self.trend_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._leader_closes.clear()
        self._proxy_closes.clear()
        self._proxy_volumes.clear()
        self._trend_lows.clear()
        self._trend_highs.clear()
        self._signaled.clear()
        self._last_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._clear_entry_state()

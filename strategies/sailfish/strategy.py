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

from strategies.sailfish.scoring import build_signal
from strategies.sailfish.scoring import relative_strength


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Sailfish balanced DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 70.0:
        return 85.0
    if peak_roe_pct >= 40.0:
        return 75.0
    if peak_roe_pct >= 25.0:
        return 60.0
    if peak_roe_pct >= 15.0:
        return 40.0
    if peak_roe_pct >= 8.0:
        return 0.0
    return None


class SailfishConfig(StrategyConfig, frozen=True):
    """ETH relative-strength leader ported from Senpi Sailfish rotator."""

    instrument_id: InstrumentId
    bar_type: BarType
    btc_instrument_id: InstrumentId
    btc_bar_type: BarType
    sol_instrument_id: InstrumentId = InstrumentId.from_str("SOLUSDT-PERP.BINANCE")
    sol_bar_type: BarType = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    use_sol_reference: bool = False
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    rs_lookback_bars: PositiveInt = 16
    min_leader_rs_pct: PositiveFloat = 1.0
    leader_margin_pct: PositiveFloat = 1.5
    min_score: PositiveFloat = 4.0
    margin_pct: PositiveFloat = 20.0
    leverage: PositiveFloat = 3.0
    max_leverage: PositiveFloat = 5.0
    phase1_max_loss_pct: PositiveFloat = 12.0
    weak_peak_minutes: PositiveInt = 480
    weak_peak_min_roe_pct: PositiveFloat = 3.0
    use_weak_peak_cut: bool = True
    hard_timeout_hours: PositiveInt = 96
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_hours: PositiveInt = 2
    per_asset_cooldown_hours: PositiveInt = 6
    max_entries_per_day: PositiveInt = 2
    allow_short: bool = False
    warmup_days: PositiveInt = 14


class Sailfish(Strategy):
    """Single-asset ETH port of Senpi Sailfish relative-strength rotator.

    Ranks ETH/BTC/SOL by 4-hour relative strength and enters long ETH when it
    clears the leader RS floor and margin-vs-runner-up gate. Multi-asset rotation
    is simplified to ETH-only trading; BTC and SOL supply ranking context only.
    Exits follow Sailfish's balanced DSL preset with weak-peak cut and 96-hour
    hard timeout.
    """

    def __init__(self, config: SailfishConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._asset_keys = ("ETH", "BTC", "SOL") if config.use_sol_reference else ("ETH", "BTC")
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(
            config.instrument_id,
            config.bar_type,
            config.signal_bar_spec,
        )
        self.btc_signal_bar_type, self.btc_composite_bar_type = self._resolve_bar_type(
            config.btc_instrument_id,
            config.btc_bar_type,
            config.signal_bar_spec,
        )
        self.sol_signal_bar_type: BarType | None = None
        self.sol_composite_bar_type: BarType | None = None
        if config.use_sol_reference:
            self.sol_signal_bar_type, self.sol_composite_bar_type = self._resolve_bar_type(
                config.sol_instrument_id,
                config.sol_bar_type,
                config.signal_bar_spec,
            )
        history = config.rs_lookback_bars + 4
        self._closes: dict[str, deque[float]] = {key: deque(maxlen=history) for key in self._asset_keys}
        self._signaled: dict[str, float] = {}
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
        self._last_entry_ns: int | None = None
        self._last_eth_entry_ns: int | None = None
        self._entries_today: int = 0
        self._entry_day: str | None = None
        self._had_position: bool = False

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

        bar_pairs = [
            (self.signal_bar_type, self.composite_bar_type),
            (self.btc_signal_bar_type, self.btc_composite_bar_type),
        ]
        if self.config.use_sol_reference:
            bar_pairs.append((self.sol_signal_bar_type, self.sol_composite_bar_type))

        for composite in (self.composite_bar_type, self.btc_composite_bar_type, self.sol_composite_bar_type):
            if composite is not None and composite not in aggregated_types:
                aggregated_types.append(composite)
                self.subscribe_bars(composite)

        for signal_type, composite in bar_pairs:
            if composite is None:
                self.request_bars(signal_type, start=start)
                self.subscribe_bars(signal_type)

        if aggregated_types:
            self.request_aggregated_bars(aggregated_types, start=start)

    def _asset_for_bar(self, bar: Bar) -> str | None:
        if bar.bar_type == self.signal_bar_type or bar.bar_type == self.composite_bar_type:
            return "ETH"
        if bar.bar_type == self.btc_signal_bar_type or bar.bar_type == self.btc_composite_bar_type:
            return "BTC"
        if self.config.use_sol_reference and (
            bar.bar_type == self.sol_signal_bar_type or bar.bar_type == self.sol_composite_bar_type
        ):
            return "SOL"
        return None

    def _append_close(self, asset: str, close: float) -> None:
        self._closes[asset].append(close)

    def _history_ready(self) -> bool:
        need = self.config.rs_lookback_bars + 1
        return all(len(self._closes[asset]) >= need for asset in self._asset_keys)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        asset = self._asset_for_bar(data)
        if asset is None:
            return
        self._append_close(asset, data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        asset = self._asset_for_bar(bar)
        if asset is None:
            return

        self._append_close(asset, bar.close.as_double())

        if asset != "ETH":
            return
        if not self._history_ready():
            return

        now_ts = bar.ts_event / 1_000_000_000.0
        ttl = float(self.config.recent_signal_ttl_seconds)
        self._signaled = {key: ts for key, ts in self._signaled.items() if ts >= now_ts - ttl * 4}

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        strength = {
            key: relative_strength(list(self._closes[key]), int(self.config.rs_lookback_bars))
            for key in self._asset_keys
        }
        is_flat = self.portfolio.is_flat(self.config.instrument_id)
        if not is_flat:
            self._had_position = True
            if self._manage_open_position(bar):
                return
            return

        if self._had_position:
            self._had_position = False

        signal = build_signal(
            strength,
            {
                "rs_lookback_bars": self.config.rs_lookback_bars,
                "min_leader_rs_pct": self.config.min_leader_rs_pct,
                "leader_margin_pct": self.config.leader_margin_pct,
                "min_score": self.config.min_score,
                "trade_asset": "ETH",
                "has_held": False,
            },
        )
        if signal is None:
            return
        if signal["direction"] == "SHORT" and not self.config.allow_short:
            return
        if self._was_recently_signaled("ETH", now_ts):
            return
        if not self._can_enter(bar):
            return

        leverage = min(float(self.config.leverage), float(self.config.max_leverage))
        self._enter(OrderSide.BUY, bar.close.as_double(), leverage, bar.ts_event, now_ts)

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

        cooldown_ns = int(timedelta(hours=self.config.cooldown_hours).total_seconds() * 1_000_000_000)
        if self._last_entry_ns is not None and (bar.ts_event - self._last_entry_ns) < cooldown_ns:
            return False

        asset_cooldown_ns = int(
            timedelta(hours=self.config.per_asset_cooldown_hours).total_seconds() * 1_000_000_000
        )
        if self._last_eth_entry_ns is not None and (bar.ts_event - self._last_eth_entry_ns) < asset_cooldown_ns:
            return False
        return True

    def _manage_open_position(self, bar: Bar) -> bool:
        if self._entry_price is None or self._entry_side is None:
            if self.portfolio.is_flat(self.config.instrument_id):
                self._clear_entry_state()
            return False

        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_minutes = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 60_000_000_000

        if roe_pct <= -float(self.config.phase1_max_loss_pct):
            self._close_position("phase1_stop")
            return True

        if held_minutes >= float(self.config.hard_timeout_hours) * 60.0:
            self._close_position("hard_timeout")
            return True

        if (
            self.config.use_weak_peak_cut
            and held_minutes >= float(self.config.weak_peak_minutes)
            and self._peak_roe_pct < float(self.config.weak_peak_min_roe_pct)
        ):
            self._close_position("weak_peak_cut")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        return True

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
        self.log.info(f"Closing Sailfish position: {reason}")
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_entry_state()

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0

    def _enter(
        self,
        side: OrderSide,
        price: float,
        leverage: float,
        ts_event: int,
        now_ts: float,
    ) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, leverage)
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
        self._entry_leverage = leverage
        self._entry_ns = ts_event
        self._peak_roe_pct = 0.0
        self._last_entry_ns = ts_event
        self._last_eth_entry_ns = ts_event
        self._entries_today += 1
        self._signaled["ETH"] = now_ts

    def _position_quantity(self, price: float, leverage: float):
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
        notional = equity * (float(self.config.margin_pct) / 100.0) * leverage
        raw_qty = notional / (price * multiplier)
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
            self.btc_composite_bar_type,
            self.sol_composite_bar_type,
            self.signal_bar_type,
            self.btc_signal_bar_type,
            self.sol_signal_bar_type,
        ):
            if bar_type is not None:
                self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for closes in self._closes.values():
            closes.clear()
        self._signaled.clear()
        self._clear_entry_state()
        self._last_entry_ns = None
        self._last_eth_entry_ns = None
        self._entries_today = 0
        self._entry_day = None
        self._had_position = False

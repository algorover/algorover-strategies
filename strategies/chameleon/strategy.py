from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.chameleon.scoring import build_thesis
from strategies.chameleon.scoring import prune_signaled
from strategies.chameleon.scoring import was_recently_signaled


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    """Chameleon mean-reversion DSL phase-2 ladder (ported from Senpi runtime.yaml)."""
    if peak_roe_pct >= 40.0:
        return 90.0
    if peak_roe_pct >= 25.0:
        return 80.0
    if peak_roe_pct >= 15.0:
        return 65.0
    if peak_roe_pct >= 10.0:
        return 50.0
    if peak_roe_pct >= 5.0:
        return 30.0
    return None


class ChameleonConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """ETH/BTC ratio mean-reversion ported from Senpi Chameleon."""

    instrument_id: InstrumentId
    bar_type: BarType
    btc_instrument_id: InstrumentId
    btc_bar_type: BarType
    lookback_bars: PositiveInt = 48
    z_entry_min: PositiveFloat = 2.0
    z_strong: PositiveFloat = 3.0
    min_score: PositiveFloat = 4.0
    vol_bonus_threshold_pct: PositiveFloat = 10.0
    require_turning: bool = False
    margin_pct: PositiveFloat = 15.0
    leverage: PositiveFloat = 4.0
    max_leverage: PositiveFloat = 5.0
    phase1_max_loss_pct: PositiveFloat = 15.0
    weak_peak_minutes: PositiveInt = 120
    weak_peak_min_roe_pct: PositiveFloat = 2.0
    hard_timeout_hours: PositiveInt = 48
    recent_signal_ttl_seconds: PositiveInt = 240
    cooldown_hours: PositiveInt = 1
    per_asset_cooldown_hours: PositiveInt = 6
    max_entries_per_day: PositiveInt = 3
    allow_short: bool = True
    initial_capital: float = 100000.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5


class Chameleon(Strategy):
    """Single-asset ETH port of Senpi Chameleon relative-value pairs trader.

    Computes ETH/BTC ratio z-score on 1-hour bars and enters when the ratio is
    extended and reverting. Multi-pair basket (SOL/ETH, SOL/BTC) and smart-money
    confirmation are removed for Tier B. Exits follow Chameleon's tight mean-reversion
    DSL preset with 48-hour hard timeout and weak-peak cut.
    """

    def __init__(self, config: ChameleonConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        history = config.lookback_bars + 8
        self._eth_closes: deque[float] = deque(maxlen=history)
        self._eth_volumes: deque[float] = deque(maxlen=history)
        self._btc_closes: deque[float] = deque(maxlen=history)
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

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.request_bars(self.config.btc_bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)
        self.subscribe_bars(self.config.btc_bar_type)

    def _is_eth_bar(self, bar: Bar) -> bool:
        return bar.bar_type == self.config.bar_type

    def _is_btc_bar(self, bar: Bar) -> bool:
        return bar.bar_type == self.config.btc_bar_type

    def _history_ready(self) -> bool:
        need = self.config.lookback_bars + 1
        return len(self._eth_closes) >= need and len(self._btc_closes) >= need

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_eth_bar(data):
            self._eth_closes.append(data.close.as_double())
            self._eth_volumes.append(data.volume.as_double())
        elif self._is_btc_bar(data):
            self._btc_closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return

        if self._is_btc_bar(bar):
            self._btc_closes.append(bar.close.as_double())
            return

        if not self._is_eth_bar(bar):
            return

        self._eth_closes.append(bar.close.as_double())
        self._eth_volumes.append(bar.volume.as_double())
        if not self._history_ready():
            return

        now_ts = bar.ts_event / 1_000_000_000.0
        ttl = float(self.config.recent_signal_ttl_seconds)
        self._signaled = prune_signaled(self._signaled, ttl, now_ts)

        thesis = build_thesis(
            list(self._eth_closes),
            list(self._btc_closes),
            list(self._eth_volumes),
            {
                "lookback_bars": self.config.lookback_bars,
                "z_entry_min": self.config.z_entry_min,
                "z_strong": self.config.z_strong,
                "min_score": self.config.min_score,
                "vol_bonus_threshold_pct": self.config.vol_bonus_threshold_pct,
                "require_turning": self.config.require_turning,
            },
        )

        if not self.portfolio.is_flat(self.config.instrument_id):
            if self._manage_open_position(bar, thesis):
                return
            return

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if thesis is None:
            return
        if thesis["direction"] == "SHORT" and not self.config.allow_short:
            return
        if was_recently_signaled(self._signaled, "ETH", ttl, now_ts):
            return
        if not self._can_enter(bar):
            return

        side = OrderSide.BUY if thesis["direction"] == "LONG" else OrderSide.SELL
        leverage = min(float(self.config.leverage), float(self.config.max_leverage))
        self._enter(side, bar.close.as_double(), leverage, bar.ts_event, now_ts)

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

    def _manage_open_position(self, bar: Bar, thesis: dict | None) -> bool:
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

        if held_minutes >= float(self.config.weak_peak_minutes) and self._peak_roe_pct < float(
            self.config.weak_peak_min_roe_pct
        ):
            self._close_position("weak_peak_cut")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        if thesis is not None:
            if self._entry_side == OrderSide.BUY and thesis["direction"] == "SHORT":
                self._close_position("opposite_reversion")
                return True
            if self._entry_side == OrderSide.SELL and thesis["direction"] == "LONG":
                self._close_position("opposite_reversion")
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
        self.log.info(f"Closing Chameleon position: {reason}")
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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.max_leverage),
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
                strategy_slug="chameleon", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chameleon", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.config.btc_bar_type)

    def on_reset(self) -> None:
        self._eth_closes.clear()
        self._eth_volumes.clear()
        self._btc_closes.clear()
        self._signaled.clear()
        self._clear_entry_state()
        self._last_entry_ns = None
        self._last_eth_entry_ns = None
        self._entries_today = 0
        self._entry_day = None

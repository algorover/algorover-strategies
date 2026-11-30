from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import OrderSizingErrorCode
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tortoise"


def _seconds_since(last_dca_ts: float | None, now_ts: float) -> float | None:
    if last_dca_ts is None:
        return None
    return max(0.0, now_ts - last_dca_ts)


def _is_dca_due(elapsed_sec: float | None, interval_sec: float) -> bool:
    if elapsed_sec is None:
        return True
    return elapsed_sec >= interval_sec


def _pick_next_dca_asset(
    assets: list[str],
    last_dca_by_asset: dict[str, float],
    interval_sec: float,
    now_ts: float,
) -> str | None:
    best_asset: str | None = None
    best_elapsed = -1.0
    for asset in assets:
        key = str(asset).upper()
        elapsed = _seconds_since(last_dca_by_asset.get(key), now_ts)
        if not _is_dca_due(elapsed, interval_sec):
            continue
        rank = float("inf") if elapsed is None else elapsed
        if rank > best_elapsed:
            best_elapsed = rank
            best_asset = key
    return best_asset


class TortoiseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Time-triggered DCA scheduler adapted from Senpi's Tortoise strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    interval_hours: PositiveFloat = 24.0
    max_leverage: PositiveFloat = 3.0
    recent_signal_ttl_seconds: PositiveInt = 240
    phase1_max_loss_pct: PositiveFloat = 15.0
    phase2_trigger_pct: PositiveFloat = 10.0
    phase2_lock_pct: PositiveFloat = 50.0
    phase2_tight_trigger_pct: PositiveFloat = 25.0
    phase2_tight_lock_pct: PositiveFloat = 70.0
    hard_timeout_days: PositiveInt = 30
    allow_pyramiding: bool = True
    max_total_fraction: PositiveFloat = 0.95
    immediate_first_dca: bool = False
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.14
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2


class Tortoise(Strategy):
    """Long-only time-triggered DCA with a simplified let-winners-run exit.

    Each signal bar checks whether the configured DCA interval has elapsed while
    flat. When due, the strategy buys one managed slice: ``order_fraction`` of
    ``initial_capital x leverage`` (the legacy ``margin_pct / 100`` slice times
    leverage) through ``capital_fraction_decision`` with the Runtime exposure
    snapshot. With ``allow_pyramiding`` the source bound ``max_total_fraction``
    (gross notional / current equity) caps adds and shrinks the last slice.
    Exits use a wide trailing stop inspired by Senpi's DSL preset instead of the
    full DSL engine; every exit cancels orders and closes reduce-only through a
    persistent latch until flat with nothing pending. A long without a usable
    average entry price (e.g. after a restart) is latch-closed.
    """

    def __init__(self, config: TortoiseConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.leverage > config.max_leverage:
            raise ValueError("leverage must not exceed max_leverage")
        if not 0.1 <= config.phase1_max_loss_pct < 100.0 * config.leverage:
            raise ValueError("phase1_max_loss_pct must be at least 0.1 and below 100 x leverage")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        self._asset_key = str(config.instrument_id.symbol).split("-")[0].upper()
        self._dca_history: dict[str, float] = {}
        self._signaled: dict[str, float] = {}
        self._entry_ts_ns: int | None = None
        self._peak_price: float | None = None
        self._started_ts: float | None = None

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
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._evaluate_bar(data, historical=True)

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar):
            return
        self._evaluate_bar(bar, historical=False)

    def _evaluate_bar(self, bar: Bar, *, historical: bool) -> None:
        if self.instrument is None:
            return
        if self._exit_pending and not historical:
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            if self._exit_pending:
                return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        now_ts = bar.ts_event / 1_000_000_000.0
        if self._started_ts is None:
            self._started_ts = now_ts
        self._prune_signaled(now_ts)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if self._manage_long(close, bar.ts_event, historical=historical):
                return
            if not self.config.allow_pyramiding:
                return
        else:
            self._entry_ts_ns = None
            self._peak_price = None

        if historical:
            return

        if not self._dca_due(now_ts):
            return
        if self._was_recently_signaled(self._asset_key, now_ts):
            return
        if self._current_exposure_fraction(close) >= float(self.config.max_total_fraction):
            return

        self._record_dca(now_ts)
        self._enter(close)

    def _dca_due(self, now_ts: float) -> bool:
        interval_sec = self.config.interval_hours * 3600.0
        history = dict(self._dca_history)
        if not self.config.immediate_first_dca and self._asset_key not in history:
            started = self._started_ts if self._started_ts is not None else now_ts
            if (now_ts - started) < interval_sec:
                return False
            history[self._asset_key] = started
        chosen = _pick_next_dca_asset([self._asset_key], history, interval_sec, now_ts)
        return chosen is not None

    def _prune_signaled(self, now_ts: float) -> None:
        ttl = float(self.config.recent_signal_ttl_seconds)
        cutoff = now_ts - (ttl * 4.0)
        self._signaled = {key: ts for key, ts in self._signaled.items() if ts >= cutoff}

    def _was_recently_signaled(self, asset: str, now_ts: float) -> bool:
        last = self._signaled.get(asset.upper())
        if last is None:
            return False
        return (now_ts - last) < float(self.config.recent_signal_ttl_seconds)

    def _record_dca(self, now_ts: float) -> None:
        key = self._asset_key
        self._dca_history[key] = now_ts
        self._signaled[key] = now_ts

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._entry_ts_ns = None
        self._peak_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not (
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        ):
            self._exit_pending = False

    def _manage_long(self, close: float, ts_event: int, *, historical: bool) -> bool:
        average_entry = self._average_entry_price()
        if average_entry is None or average_entry <= 0.0:
            if historical:
                return False
            self._latch_exit(True)  # unknown entry price: fail closed
            return True

        if self._entry_ts_ns is None:
            self._entry_ts_ns = ts_event
            self._peak_price = close
        else:
            self._peak_price = max(self._peak_price or close, close)

        if historical:
            return False

        roe_pct = self._return_on_equity(average_entry, close)
        peak_roe_pct = self._return_on_equity(average_entry, self._peak_price or close)

        if roe_pct <= -float(self.config.phase1_max_loss_pct):
            self._latch_exit(True)
            return True

        if self._entry_ts_ns is not None:
            elapsed_days = (ts_event - self._entry_ts_ns) / (86_400 * 1_000_000_000)
            if elapsed_days >= float(self.config.hard_timeout_days):
                self._latch_exit(True)
                return True

        lock_pct = self._active_lock_pct(peak_roe_pct)
        if lock_pct is not None and peak_roe_pct > 0.0:
            floor_roe = peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._latch_exit(True)
                return True
        return False

    def _active_lock_pct(self, peak_roe_pct: float) -> float | None:
        if peak_roe_pct >= float(self.config.phase2_tight_trigger_pct):
            return float(self.config.phase2_tight_lock_pct)
        if peak_roe_pct >= float(self.config.phase2_trigger_pct):
            return float(self.config.phase2_lock_pct)
        return None

    def _return_on_equity(self, entry: float, price: float) -> float:
        return ((price - entry) / entry) * 100.0 * float(self.config.leverage)

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _current_exposure_fraction(self, price: float) -> float:
        """Gross notional plus reserved opening notional over Runtime current equity."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
        except OrderSizingError:
            return float("inf")  # unknown exposure: no add
        if snapshot.current_equity <= 0.0:
            return float("inf")
        return (
            snapshot.current_gross_exposure + snapshot.reserved_open_order_exposure
        ) / snapshot.current_equity

    def _position_quantity(self, price: float):
        """Size one DCA slice from the Runtime snapshot (source bound max_total_fraction)."""
        c = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [c.instrument_id], fallback_price=price,
            )
            remaining = float(c.max_total_fraction) * snapshot.current_equity - (
                snapshot.current_gross_exposure + snapshot.reserved_open_order_exposure
            )
            if remaining <= 0.0:
                raise OrderSizingError(
                    OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                    "strategy DCA exposure budget is exhausted",
                    context={
                        "current_equity": snapshot.current_equity,
                        "current_gross_exposure": snapshot.current_gross_exposure,
                        "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                        "maximum_notional": float(c.max_total_fraction) * snapshot.current_equity,
                    },
                )
            base = float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                strategy_size_multiplier=min(1.0, remaining / base),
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id), error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id),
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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self._dca_history.clear()
        self._signaled.clear()
        self._entry_ts_ns = None
        self._peak_price = None
        self._started_ts = None
        self._exit_pending = False

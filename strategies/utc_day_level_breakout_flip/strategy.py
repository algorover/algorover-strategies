from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "utc-day-level-breakout-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _utc_timestamp(bar: Bar) -> datetime:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)


class UtcDayLevelBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    opening_range_minutes: PositiveInt = 570
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class UtcDayLevelBreakoutFlip(Strategy):
    """UTC day HOD/LOD/PMH/PML/PDH/PDL breakout and target exits.

    FMZ index 5488 (Multi-Period-Price-Level-Breakout-Trend-Trading-System.md).
    Crypto adaptation: UTC calendar day replaces US cash session; opening-range
    high/low covers the first 570 minutes (Pine premarket 00:00-09:30 analog).
    Long on cross above PMH or PDH; short on cross below PML or PDL; exit long
    at HOD cross, short at LOD cross. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` plus ``1-DAY-LAST-EXTERNAL`` for PDH/PDL seed.

    2026-08-21: HOD/LOD exits include the current bar high/low before crossover
    checks, matching Pine ``request.security(..., 'D', high/low)``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries only from flat. A
    HOD/LOD target exit closes reduce-only and a same-bar breakout opens only in
    ``on_position_closed`` once flat with no pending orders. The source has no loss
    exit, so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is
    checked on completed bars; it cancels open orders and closes reduce-only, latched
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open after
    target exits, percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: UtcDayLevelBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._day_key: int | None = None
        self._day_high = 0.0
        self._day_low = 0.0
        self._pm_high: float | None = None
        self._pm_low: float | None = None
        self._pdh = 0.0
        self._pdl = 0.0
        self._prev_close: float | None = None
        self._prev_pm_high: float | None = None
        self._prev_pm_low: float | None = None
        self._prev_pdh = 0.0
        self._prev_pdl = 0.0
        self._prev_day_high = 0.0
        self._prev_day_low = 0.0
        self._daily_ready = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._seed_prior_day(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._seed_prior_day(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        eff_day_high, eff_day_low = self._effective_day_extremes(bar)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        target_exit = (
            is_long and self._crossed_over(self._prev_close, close, self._prev_day_high, eff_day_high)
        ) or (
            is_short and self._crossed_under(self._prev_close, close, self._prev_day_low, eff_day_low)
        )
        # Level state advances on every signal bar, whatever the order path does.
        signals = self._advance(bar, trade=True)
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = target_exit = False
        if target_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            # A same-bar breakout opens only after the close is confirmed flat.
            self._deferred_entry = self._entry_from(signals, close)
            return
        if in_position or self._has_pending():
            return
        entry = self._entry_from(signals, close)
        if entry is not None:
            self._open(*entry)

    def _entry_from(self, signals: dict[str, bool] | None, close: float) -> tuple[OrderSide, float] | None:
        if signals is None:
            return None
        if signals["long"] and self.config.allow_long:
            return OrderSide.BUY, close
        if signals["short"] and self.config.allow_short:
            return OrderSide.SELL, close
        return None

    def _seed_prior_day(self, bar: Bar) -> None:
        self._pdh = bar.high.as_double()
        self._pdl = bar.low.as_double()
        self._daily_ready = True

    def _minutes_into_day(self, ts: datetime) -> int:
        return ts.hour * 60 + ts.minute

    def _effective_day_extremes(self, bar: Bar) -> tuple[float, float]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        ts = _utc_timestamp(bar)
        day_key = ts.year * 10000 + ts.month * 100 + ts.day
        if self._day_key is None or self._day_key != day_key:
            return high, low
        return max(self._day_high, high), min(self._day_low, low)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        if not self._daily_ready:
            return None

        ts = _utc_timestamp(bar)
        day_key = ts.year * 10000 + ts.month * 100 + ts.day
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if self._day_key != day_key:
            self._day_key = day_key
            self._day_high = high
            self._day_low = low
            self._pm_high = high
            self._pm_low = low
        else:
            self._day_high = max(self._day_high, high)
            self._day_low = min(self._day_low, low)
            if self._minutes_into_day(ts) < int(self.config.opening_range_minutes):
                self._pm_high = high if self._pm_high is None else max(self._pm_high, high)
                self._pm_low = low if self._pm_low is None else min(self._pm_low, low)

        prev_close = self._prev_close
        prev_pm_high = self._prev_pm_high
        prev_pm_low = self._prev_pm_low
        prev_pdh = self._prev_pdh
        prev_pdl = self._prev_pdl
        prev_day_high = self._prev_day_high
        prev_day_low = self._prev_day_low

        self._prev_close = close
        self._prev_pm_high = self._pm_high
        self._prev_pm_low = self._pm_low
        self._prev_pdh = self._pdh
        self._prev_pdl = self._pdl
        self._prev_day_high = self._day_high
        self._prev_day_low = self._day_low

        if not trade or prev_close is None or self._pm_high is None or self._pm_low is None:
            return None

        long_cross = (
            self._crossed_over(prev_close, close, prev_pm_high, self._pm_high)
            or self._crossed_over(prev_close, close, prev_pdh, self._pdh)
        )
        short_cross = (
            self._crossed_under(prev_close, close, prev_pm_low, self._pm_low)
            or self._crossed_under(prev_close, close, prev_pdl, self._pdl)
        )
        return {"long": long_cross, "short": short_cross}

    @staticmethod
    def _crossed_over(prev_close: float | None, close: float, prev_level: float | None, level: float) -> bool:
        if prev_close is None or prev_level is None:
            return False
        return prev_close <= prev_level and close > level

    @staticmethod
    def _crossed_under(prev_close: float | None, close: float, prev_level: float | None, level: float) -> bool:
        if prev_close is None or prev_level is None:
            return False
        return prev_close >= prev_level and close < level

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._day_key = None
        self._prev_close = None
        self._daily_ready = False
        self._exit_pending = False
        self._deferred_entry = None

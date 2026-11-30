from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


def _pine_ema(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    k = 2.0 / (period + 1.0)
    ema = sum(values[:period]) / period
    for value in values[period:]:
        ema = value * k + ema * (1.0 - k)
    return ema


STRATEGY_SLUG = "monthly-close-ema-stance-long"


class MonthlyCloseEmaStanceLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 8
    use_exponential: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 500
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MonthlyCloseEmaStanceLong(Strategy):
    """Monthly close above monthly MA long stance; flat when close drops below MA.

    FMZ index 4754 (Monthly-Close-Price-and-Moving-Average-Crossover-Strategy.md).
    Executable Pine compares monthly ``close`` from ``request.security(..., "M", ...)``
    against monthly EMA/SMA(8) on the same series: ``strategy.entry`` when close > MA,
    ``strategy.close`` when close < MA (sticky stance, not crossover). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; monthly series aggregated from daily
    bars (forming month close updates intra-month like Pine security). Default EMA(8).
    Managed ``order_fraction`` replaces Pine 100% equity sizing.

    One long position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot, and no entry is
    submitted while a position or any order is live. V3 adds a ``stop_loss_pct``
    loss exit from the actual average entry price (``avg_px_open``, so it survives
    a restart), checked on completed bar lows; the stop, and a position without a
    strategy long position record, close through a persistent exit latch (cancel
    orders, keep closing reduce-only until flat; no entry meanwhile).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, added percent stop
    and exit latch.
    """

    def __init__(self, config: MonthlyCloseEmaStanceLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._completed_monthly_closes: list[float] = []
        self._current_month: tuple[int, int] | None = None
        self._forming_month_close: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        bullish, bearish = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(in_position):
            return
        if self._has_pending():
            return
        if in_position:
            entry = self._average_entry()
            if entry is None or not is_long:
                # Position without a strategy long record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if self._stop_hit(bar.high.as_double(), bar.low.as_double(), entry, is_long=True):
                self._latch_exit(True)
                return
        if bullish and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif bearish and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _month_key(self, ts_event: int) -> tuple[int, int]:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.year, dt.month

    def _monthly_close_series(self) -> list[float]:
        series = list(self._completed_monthly_closes)
        if self._forming_month_close is not None:
            series.append(self._forming_month_close)
        return series

    def _monthly_ma(self) -> float | None:
        series = self._monthly_close_series()
        period = int(self.config.ma_period)
        if len(series) < period:
            return None
        if self.config.use_exponential:
            return _pine_ema(series, period)
        return sum(series[-period:]) / period

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        month_key = self._month_key(bar.ts_event)
        if self._current_month != month_key:
            if self._forming_month_close is not None:
                self._completed_monthly_closes.append(self._forming_month_close)
            self._current_month = month_key
        self._forming_month_close = close

        ma = self._monthly_ma()
        if ma is None or self._forming_month_close is None:
            return False, False

        bullish = self._forming_month_close > ma
        bearish = self._forming_month_close < ma
        if not trade:
            return False, False
        return bullish, bearish

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _qty(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._completed_monthly_closes.clear()
        self._current_month = None
        self._forming_month_close = None
        self._exit_pending = False

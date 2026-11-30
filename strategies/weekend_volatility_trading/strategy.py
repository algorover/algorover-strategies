from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "weekend-volatility-trading"


def _entry_side(
    *,
    weekday: int,
    close: float,
    friday_close: float | None,
    deviation_threshold: float,
) -> OrderSide | None:
    """Return the source entry direction for a UTC weekend bar."""
    if weekday not in (5, 6) or friday_close is None:
        return None
    if close > friday_close * (1.0 + deviation_threshold):
        return OrderSide.SELL
    if close < friday_close * (1.0 - deviation_threshold):
        return OrderSide.BUY
    return None


def _profit_target_reached(
    *,
    open_profit: float | None,
    initial_capital: float,
    profit_taking_percent_threshold: float,
) -> bool:
    """Match the strict source comparison against initial capital."""
    return (
        open_profit is not None
        and open_profit / initial_capital > profit_taking_percent_threshold
    )


class WeekendVolatilityTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_taking_percent_threshold: PositiveFloat = 0.03
    deviation_threshold: PositiveFloat = 0.045
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 50_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0446442


class WeekendVolatilityTradingStrategy(Strategy):
    """Trade weekend deviations from the final Friday UTC close.

    The source uses one-hour bars, one fixed-size position, strict 4.5 percent
    entry thresholds, a profit target based on initial capital, and a Monday
    exit. Pine's default pyramiding limit makes its repeated same-direction
    entry calls ineffective while a position is already open.

    V3: the source fixed quantity is replaced by ``initial_capital x leverage x
    order_fraction`` under the Runtime current-equity exposure cap. An added
    ``stop_loss_pct`` from the actual average fill (restart-safe) closes
    reduce-only through a persistent exit latch; entries remain flat-only.
    """

    def __init__(self, config: WeekendVolatilityTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.deviation_threshold >= 1.0:
            raise ValueError("deviation_threshold must be less than 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._friday_close: float | None = None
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
            self._record_friday_close(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        calendar = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        weekday = calendar.weekday()
        close = bar.close.as_double()
        self._record_friday_close(bar, weekday=weekday)

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False

        if weekday == 0:
            if in_position and not self._has_pending_orders():
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if not in_position:
            self._try_entry(weekday, close)
            return
        if self._profit_target_reached() and not self._has_pending_orders():
            self.close_all_positions(instrument_id, reduce_only=True)

    def _record_friday_close(self, bar: Bar, weekday: int | None = None) -> None:
        if weekday is None:
            weekday = datetime.fromtimestamp(
                bar.ts_event / 1_000_000_000,
                tz=timezone.utc,
            ).weekday()
        if weekday == 4:
            self._friday_close = bar.close.as_double()

    def _try_entry(self, weekday: int, close: float) -> None:
        side = _entry_side(
            weekday=weekday,
            close=close,
            friday_close=self._friday_close,
            deviation_threshold=float(self.config.deviation_threshold),
        )
        if side is None or self._has_pending_orders():
            return
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _profit_target_reached(self) -> bool:
        unrealized = self.portfolio.unrealized_pnl(self.config.instrument_id)
        open_profit = unrealized.as_double() if unrealized is not None else None
        return _profit_target_reached(
            open_profit=open_profit,
            initial_capital=float(self.config.initial_capital),
            profit_taking_percent_threshold=float(self.config.profit_taking_percent_threshold),
        )

    def _has_pending_orders(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._friday_close = None
        self._exit_pending = False

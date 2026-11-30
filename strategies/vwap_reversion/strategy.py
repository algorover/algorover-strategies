from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import VolumeWeightedAveragePrice
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "vwap-reversion"


def deviation_pct(close: float, vwap: float) -> float:
    """Return percentage distance of ``close`` above the session VWAP."""
    if vwap <= 0.0:
        raise ValueError("vwap must be positive")
    return (close - vwap) / vwap * 100.0


def roll_session_bars(
    *,
    current_session_date: date | None,
    bars_in_session: int,
    bar_date: date,
) -> tuple[date, int]:
    """Advance session bookkeeping for a UTC calendar day."""
    if current_session_date != bar_date:
        return bar_date, 1
    return current_session_date, bars_in_session + 1


def entry_signal(
    *,
    deviation: float,
    entry_deviation_pct: float,
    allow_short: bool,
    session_ready: bool,
) -> OrderSide | None:
    """Return an entry side when flat and the session VWAP is mature enough."""
    if not session_ready:
        return None
    if deviation <= -entry_deviation_pct:
        return OrderSide.BUY
    if allow_short and deviation >= entry_deviation_pct:
        return OrderSide.SELL
    return None


def should_exit_long(
    *,
    deviation: float,
    take_profit_deviation_pct: float,
    stop_deviation_pct: float,
) -> bool:
    """Exit a long when price reverts near VWAP or extends further below it."""
    return (
        deviation >= -take_profit_deviation_pct
        or deviation <= -stop_deviation_pct
    )


def should_exit_short(
    *,
    deviation: float,
    take_profit_deviation_pct: float,
    stop_deviation_pct: float,
) -> bool:
    """Exit a short when price reverts near VWAP or extends further above it."""
    return (
        deviation <= take_profit_deviation_pct
        or deviation >= stop_deviation_pct
    )


def decide_bar_action(
    *,
    deviation: float,
    is_long: bool,
    is_short: bool,
    entry_deviation_pct: float,
    take_profit_deviation_pct: float,
    stop_deviation_pct: float,
    allow_short: bool,
    session_ready: bool,
) -> str | None:
    """Decide the next action for a completed signal bar.

    Returns ``"exit"``, ``"enter_long"``, ``"enter_short"``, or ``None``.
    Exit decisions intentionally ignore ``session_ready`` so a new UTC day
    cannot trap an open position behind the VWAP maturity gate.
    """
    if is_long and should_exit_long(
        deviation=deviation,
        take_profit_deviation_pct=take_profit_deviation_pct,
        stop_deviation_pct=stop_deviation_pct,
    ):
        return "exit"
    if is_short and should_exit_short(
        deviation=deviation,
        take_profit_deviation_pct=take_profit_deviation_pct,
        stop_deviation_pct=stop_deviation_pct,
    ):
        return "exit"
    if is_long or is_short:
        return None

    side = entry_signal(
        deviation=deviation,
        entry_deviation_pct=entry_deviation_pct,
        allow_short=allow_short,
        session_ready=session_ready,
    )
    if side == OrderSide.BUY:
        return "enter_long"
    if side == OrderSide.SELL:
        return "enter_short"
    return None


def bar_utc_date(bar: Bar) -> date:
    """Extract the UTC calendar date from a bar event timestamp."""
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class VwapReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Intraday mean reversion around the UTC session VWAP."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    entry_deviation_pct: PositiveFloat = 1.5
    take_profit_deviation_pct: PositiveFloat = 0.2
    stop_deviation_pct: PositiveFloat = 4.0
    min_bars_in_session: PositiveInt = 4
    allow_short: bool = True
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 6.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapReversion(Strategy):
    """Long/short mean reversion around the UTC session VWAP.

    Opens against large deviations from the session volume-weighted average
    price and flattens when price returns near VWAP or stretches further to a
    protective stop. Venue and market selection belong in presets.

    V3: ``order_fraction`` of initial capital x leverage under the Runtime exposure
    cap; the VWAP-relative stop moves with the session VWAP, so an added
    ``stop_loss_pct`` from the actual average fill latches reduce-only closes.
    """

    def __init__(self, config: VwapReversionConfig) -> None:
        super().__init__(config)
        if config.take_profit_deviation_pct >= config.entry_deviation_pct:
            raise ValueError("take_profit_deviation_pct must be less than entry_deviation_pct")
        if config.entry_deviation_pct >= config.stop_deviation_pct:
            raise ValueError("entry_deviation_pct must be less than stop_deviation_pct")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")

        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.vwap = VolumeWeightedAveragePrice()
        self._current_session_date: date | None = None
        self._bars_in_session: int = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_session(data)
            self.vwap.handle_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._update_session(bar)
        self.vwap.handle_bar(bar)
        if self._guard(bar):
            return
        if not self.vwap.initialized or self.vwap.value <= 0.0:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        deviation = deviation_pct(close, self.vwap.value)
        action = decide_bar_action(
            deviation=deviation,
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
            is_short=self.portfolio.is_net_short(self.config.instrument_id),
            entry_deviation_pct=self.config.entry_deviation_pct,
            take_profit_deviation_pct=self.config.take_profit_deviation_pct,
            stop_deviation_pct=self.config.stop_deviation_pct,
            allow_short=self.config.allow_short,
            session_ready=self._bars_in_session >= self.config.min_bars_in_session,
        )
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action == "enter_long":
            self._enter(OrderSide.BUY, close)
            return
        if action == "enter_short":
            self._enter(OrderSide.SELL, close)

    def _guard(self, bar: Bar) -> bool:
        """V3 exit latch and loss exit; True means the bar is consumed by the exit path."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return True
        if (is_long or is_short) and self._stop_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return True
        return False

    def _update_session(self, bar: Bar) -> None:
        self._current_session_date, self._bars_in_session = roll_session_bars(
            current_session_date=self._current_session_date,
            bars_in_session=self._bars_in_session,
            bar_date=bar_utc_date(bar),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _position_quantity(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (None without a record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state).

        A net position without a strategy position record exits rather than stay unprotected.
        """
        entry = self._avg_entry()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.vwap.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._current_session_date = None
        self._bars_in_session = 0

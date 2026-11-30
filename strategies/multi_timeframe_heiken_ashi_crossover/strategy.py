from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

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


STRATEGY_SLUG = "multi-timeframe-heiken-ashi-crossover"


class MultiTimeframeHeikenAshiCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ multi-timeframe Heikin-Ashi strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    timeframe_1: str = "D"
    timeframe_2: str = "W"
    timeframe_3: str = "M"
    long_enabled: bool = True
    short_enabled: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 110
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


@dataclass
class _RawCandle:
    """Mutable OHLC aggregate for one calendar period."""

    open: float
    high: float
    low: float
    close: float

    def add(self, high: float, low: float, close: float) -> None:
        self.high = max(self.high, high)
        self.low = min(self.low, low)
        self.close = close


class _HeikinAshiState:
    """Convert completed raw candles to the recursive Heikin-Ashi form."""

    def __init__(self) -> None:
        self.previous_open: float | None = None
        self.previous_close: float | None = None

    def update(self, candle: _RawCandle) -> int:
        """Return 1 for bearish, 2 for bullish, and 3 for a flat HA candle."""
        ha_close = (candle.open + candle.high + candle.low + candle.close) / 4.0
        ha_open = (
            (candle.open + candle.close) / 2.0
            if self.previous_open is None or self.previous_close is None
            else (self.previous_open + self.previous_close) / 2.0
        )
        self.previous_open = ha_open
        self.previous_close = ha_close
        if ha_open > ha_close:
            return 1
        if ha_open < ha_close:
            return 2
        return 3

    def reset(self) -> None:
        self.previous_open = None
        self.previous_close = None


class _MultiTimeframeHeikinAshi:
    """Build completed daily, weekly, and monthly HA directions from daily bars."""

    def __init__(self) -> None:
        self.states = {period: _HeikinAshiState() for period in ("D", "W", "M")}
        self.directions: dict[str, int | None] = {period: None for period in ("D", "W", "M")}
        self.week_key: tuple[int, int] | None = None
        self.month_key: tuple[int, int] | None = None
        self.week_candle: _RawCandle | None = None
        self.month_candle: _RawCandle | None = None

    def update(
        self,
        trading_day: date,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> dict[str, int | None]:
        """Return retained D/W/M directions after consuming one completed daily bar."""
        daily = _RawCandle(open_price, high_price, low_price, close_price)
        self.directions["D"] = self.states["D"].update(daily)

        iso_year, iso_week, _ = trading_day.isocalendar()
        week_key = (iso_year, iso_week)
        if week_key != self.week_key:
            self.week_key = week_key
            self.week_candle = _RawCandle(open_price, high_price, low_price, close_price)
        else:
            assert self.week_candle is not None
            self.week_candle.add(high_price, low_price, close_price)
        if trading_day.weekday() == 6:
            assert self.week_candle is not None
            self.directions["W"] = self.states["W"].update(self.week_candle)

        month_key = (trading_day.year, trading_day.month)
        if month_key != self.month_key:
            self.month_key = month_key
            self.month_candle = _RawCandle(open_price, high_price, low_price, close_price)
        else:
            assert self.month_candle is not None
            self.month_candle.add(high_price, low_price, close_price)
        if trading_day.day == monthrange(trading_day.year, trading_day.month)[1]:
            assert self.month_candle is not None
            self.directions["M"] = self.states["M"].update(self.month_candle)

        return dict(self.directions)

    def reset(self) -> None:
        for state in self.states.values():
            state.reset()
        self.directions = {period: None for period in ("D", "W", "M")}
        self.week_key = None
        self.month_key = None
        self.week_candle = None
        self.month_candle = None


def _signal_state(
    directions: dict[str, int | None],
    timeframes: tuple[str, str, str],
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit flags."""
    selected = tuple(directions[timeframe] for timeframe in timeframes)
    if any(direction is None for direction in selected):
        return False, False, False, False
    return (
        all(direction == 2 for direction in selected),
        all(direction == 1 for direction in selected),
        any(direction == 1 for direction in selected),
        any(direction == 2 for direction in selected),
    )


class MultiTimeframeHeikenAshiCrossover(Strategy):
    """Trade alignment of daily, weekly, and monthly Heikin-Ashi directions.

    Managed runtime (Strategy Refactor V3): every opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A flip (only
    possible with ``short_enabled``) closes the opposite position reduce-only first
    and opens the new side from ``on_position_closed`` once flat with no pending
    orders. The source has no loss exit, so an added ``stop_loss_pct`` stop from the
    actual average fill cancels open orders and latches reduce-only closing until
    flat (no entry on that path).
    """

    def __init__(self, config: MultiTimeframeHeikenAshiCrossoverConfig) -> None:
        super().__init__(config)
        supported = {"D", "W", "M"}
        timeframes = (config.timeframe_1, config.timeframe_2, config.timeframe_3)
        if any(timeframe not in supported for timeframe in timeframes):
            raise ValueError("timeframes must use D, W, or M")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.timeframes = timeframes
        self._signals = _MultiTimeframeHeikinAshi()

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        flags = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            self._latch_exit(in_position)
            return
        if flags is None or self._has_pending():
            return
        enter_long, enter_short, exit_long, exit_short = flags

        target_side: OrderSide | None = None
        if enter_long and self.config.long_enabled:
            target_side = OrderSide.BUY
        elif enter_short and self.config.short_enabled:
            target_side = OrderSide.SELL

        if target_side is not None:
            if (target_side == OrderSide.BUY and is_long) or (
                target_side == OrderSide.SELL and is_short
            ):
                return
            if is_long or is_short:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (target_side, bar.close.as_double())
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._submit_entry(target_side, bar.close.as_double())
        elif (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        trading_day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC).date()
        directions = self._signals.update(
            trading_day,
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        return _signal_state(directions, self.timeframes)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()

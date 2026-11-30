from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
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


STRATEGY_SLUG = "vwap-mtf-stock-strategy"


class _RollingMean:
    """Maintain a fixed-length arithmetic mean in constant time."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque()
        self._total = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._total += value
        if len(self._values) > self._length:
            self._total -= self._values.popleft()
        if len(self._values) < self._length:
            return None
        return self._total / self._length


class _SignalState:
    """Replicate the Pine volatility-band crosses and weekly VWAP state."""

    def __init__(self, length: int, multiplier: float) -> None:
        self._source_mean = _RollingMean(length)
        self._range_mean = _RollingMean(length)
        self._multiplier = multiplier
        self._previous_source: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._week: tuple[int, int] | None = None
        self._weekly_price_volume = 0.0
        self._weekly_volume = 0.0

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp_ns: int,
        tick_size: float,
    ) -> tuple[float | None, bool, float] | None:
        """Return ``(entry_stop, exit_long, weekly_vwap)`` after warm-up."""
        source = sqrt((high * high + low * low + open_price * open_price + close * close) / 8.0)
        source_mean = self._source_mean.update(source)
        range_mean = self._range_mean.update(high - low)

        event_date = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, timezone.utc)
        iso = event_date.isocalendar()
        week = (iso.year, iso.week)
        if week != self._week:
            self._week = week
            self._weekly_price_volume = 0.0
            self._weekly_volume = 0.0
        ohlc4 = (open_price + high + low + close) / 4.0
        self._weekly_price_volume += ohlc4 * volume
        self._weekly_volume += volume
        weekly_vwap = (
            self._weekly_price_volume / self._weekly_volume
            if self._weekly_volume > 0.0
            else float("nan")
        )

        if source_mean is None or range_mean is None:
            return None
        upper = source_mean + range_mean * self._multiplier
        lower = source_mean - range_mean * self._multiplier
        entry_stop = None
        exit_long = False
        if (
            self._previous_source is not None
            and self._previous_upper is not None
            and self._previous_lower is not None
        ):
            crossed_upper = self._previous_source <= self._previous_upper and source > upper
            crossed_lower = self._previous_source >= self._previous_lower and source < lower
            if crossed_upper and close > weekly_vwap:
                entry_stop = high + tick_size
            exit_long = crossed_lower and close < weekly_vwap
        self._previous_source = source
        self._previous_upper = upper
        self._previous_lower = lower
        return entry_stop, exit_long, weekly_vwap


class VwapMtfStockStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 27
    multiplier: float = 0.0
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class VwapMtfStockStrategy(Strategy):
    """Long-only hourly volatility-band strategy with weekly VWAP confirmation.

    The implementation follows FMZ strategy 439088. It submits a buy stop one
    tick above the signal bar and exits an open long on the confirmed lower
    cross. The source's daily VWAP booleans are unused by its order flow.

    V3: the source fixed 1-unit size becomes ``order_fraction`` of initial capital x
    leverage under the Runtime exposure cap (the resting stop entry counts as reserved
    exposure); an added ``stop_loss_pct`` from the actual average fill latches
    reduce-only closes and cancels the resting entry.
    """

    def __init__(self, config: VwapMtfStockStrategyConfig) -> None:
        super().__init__(config)
        if config.multiplier < 0.0:
            raise ValueError("multiplier must be non-negative")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(int(config.length), float(config.multiplier))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        result = self._advance(bar, trade=True)
        if self._guard(bar) or result is None:
            return
        entry_stop, exit_long, _ = result
        instrument_id = self.config.instrument_id
        if exit_long and self.portfolio.is_net_long(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        if entry_stop is None or self.portfolio.is_net_long(instrument_id) or self._has_pending():
            return
        trigger = self.instrument.make_price(entry_stop)
        quantity = self._quantity(float(trigger))
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                trigger_price=trigger,
            ),
        )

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float | None, bool, float] | None:
        tick_size = self.instrument.price_increment.as_double() if self.instrument is not None else 0.0
        result = self._signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            timestamp_ns=bar.ts_event,
            tick_size=tick_size,
        )
        if not trade:
            return result
        return result

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

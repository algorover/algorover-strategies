from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from enum import Enum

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-vwap-dual-stop-trend"


class TrendSignal(Enum):
    LONG = "long"
    SHORT = "short"


class EmaVwapSignal:
    """Generate the source EMA cross signals with a session VWAP filter."""

    def __init__(self, fast_period: int, slow_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self._session_date: date | None = None
        self._price_volume = 0.0
        self._volume = 0.0

    def update(
        self,
        close: float,
        volume: float,
        session_date: date,
    ) -> TrendSignal | None:
        had_emas = self.fast.initialized and self.slow.initialized
        previous_fast = float(self.fast.value) if had_emas else 0.0
        previous_slow = float(self.slow.value) if had_emas else 0.0
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if session_date != self._session_date:
            self._session_date = session_date
            self._price_volume = 0.0
            self._volume = 0.0
        self._price_volume += close * volume
        self._volume += volume
        vwap = self._price_volume / self._volume if self._volume > 0.0 else close
        if not had_emas or not self.fast.initialized or not self.slow.initialized:
            return None
        current_fast = float(self.fast.value)
        current_slow = float(self.slow.value)
        if close <= vwap:
            return None
        if previous_fast <= previous_slow and current_fast > current_slow:
            return TrendSignal.LONG
        if previous_fast >= previous_slow and current_fast < current_slow:
            return TrendSignal.SHORT
        return None


def stop_price(entry_price: float, stop_percent: float, is_long: bool) -> float:
    """Return the fixed stop price; source percentages are percentage points."""
    fraction = stop_percent * 0.01
    return entry_price * (1.0 - fraction if is_long else 1.0 + fraction)


class EmaVwapDualStopTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 5
    slow_period: PositiveInt = 20
    long_stop_percent: PositiveFloat = 0.05
    short_stop_percent: PositiveFloat = 0.05
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class EmaVwapDualStopTrend(Strategy):
    """Trade both EMA cross directions above daily VWAP with fixed stops.

    This ports the executable behavior of FMZ strategy 440294. Both long and
    short signals require close above session VWAP. A stop is placed from the
    actual average entry price after each position opens. The source labels the
    stops as dynamic, but its formula is fixed relative to average entry price.

    Strategy Refactor V3 (2026-09-26): the fixed ``order_quantity`` (1 BTC) became a
    managed ``order_fraction`` sized through the shared capital-fraction decision with
    the Runtime exposure snapshot. An opposite signal cancels the stop and closes the
    open position reduce-only first; the new side opens only from
    ``on_position_closed`` once the account is flat with no pending orders. A position
    without a working reduce-only stop (for example after a restart) gets the stop
    rebuilt from the actual ``avg_px_open``, or is closed through a persistent exit
    latch when that level is already breached or no position record exists.
    """

    def __init__(self, config: EmaVwapDualStopTrendConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_stop_percent", "short_stop_percent"):
            if not 0.01 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = EmaVwapSignal(
            fast_period=int(config.fast_period),
            slow_period=int(config.slow_period),
        )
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and not self._exit_pending and not self._has_protective_stop():
            self._restore_stop(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        if self._exit_pending:
            if self._latch_exit():
                return
            is_long = is_short = False
        if signal is None or self._has_inflight_orders():
            return
        side = OrderSide.BUY if signal is TrendSignal.LONG else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        self.cancel_all_orders(instrument_id)
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_entry(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

    def _has_protective_stop(self) -> bool:
        return any(
            order.is_reduce_only
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _restore_stop(self, high: float, low: float, *, is_long: bool) -> None:
        """Rebuild the source stop from the actual fill, or latch-close when undefined."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            self._exit_pending = True
            return
        pct = float(self.config.long_stop_percent if is_long else self.config.short_stop_percent)
        breached = (
            low * 100.0 <= entry * (100.0 - pct)
            if is_long
            else high * 100.0 >= entry * (100.0 + pct)
        )
        if breached:
            self._exit_pending = True
            return
        self._submit_stop(entry, positions[0].quantity, is_long=is_long)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def on_position_opened(self, event) -> None:
        """Attach the source stop to the newly established net position."""
        if self.instrument is None or event.instrument_id != self.config.instrument_id:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        percent = (
            float(self.config.long_stop_percent)
            if is_long
            else float(self.config.short_stop_percent)
        )
        self._submit_stop(float(event.avg_px_open), event.quantity, is_long=is_long, percent=percent)

    def _submit_stop(self, entry: float, quantity, *, is_long: bool, percent: float | None = None) -> None:
        if percent is None:
            percent = float(
                self.config.long_stop_percent if is_long else self.config.short_stop_percent,
            )
        trigger = stop_price(entry, percent, is_long)
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=quantity,
                trigger_price=self.instrument.make_price(trigger),
                reduce_only=True,
            ),
        )

    def _update_signal(self, bar: Bar) -> TrendSignal | None:
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            tz=timezone.utc,
        ).date()
        return self._signals.update(
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            session_date=session_date,
        )

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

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

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals = EmaVwapSignal(
            fast_period=int(self.config.fast_period),
            slow_period=int(self.config.slow_period),
        )

from __future__ import annotations

from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pair-trading-strategy"


class PairTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the executable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    entry_zscore: float = 2.0
    start_year: PositiveInt = 2016
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class _RollingBands:
    """Pine-compatible population bands with an SMA center."""

    def __init__(self, length: int, multiplier: float) -> None:
        self.length = length
        self.multiplier = multiplier
        self._values: list[float] = []
        self.middle: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.middle is not None

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) > self.length:
            self._values.pop(0)
        if len(self._values) < self.length:
            return

        middle = sum(self._values) / self.length
        variance = sum((item - middle) ** 2 for item in self._values) / self.length
        deviation = self.multiplier * sqrt(max(variance, 0.0))
        self.middle = middle
        self.upper = middle + deviation
        self.lower = middle - deviation

    def reset(self) -> None:
        self._values.clear()
        self.middle = None
        self.upper = None
        self.lower = None


class PairTradingStrategy(Strategy):
    """Single-instrument FMZ band-cross strategy for long and short entries.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``trade_size`` of 1 BTC, mapped to ``order_fraction`` from the benchmark-window median
    close). An opposite band cross closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The source exits only on the
    SMA cross, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PairTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.bands = _RollingBands(config.sma_length, config.entry_zscore)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_middle: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        long_entry, short_entry, exit_signal = self._update_signals(close)

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not self.bands.initialized or self._bar_year(bar) < self.config.start_year:
            return
        if self._has_pending():
            return

        if is_long or is_short:
            if exit_signal:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

            reversal = OrderSide.SELL if is_long and short_entry else None
            if is_short and long_entry:
                reversal = OrderSide.BUY
            if reversal is not None:
                self._flip(reversal, close)
            return

        # Pine evaluates the short entry after the long entry on the same bar.
        side = OrderSide.SELL if short_entry else OrderSide.BUY if long_entry else None
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _update_signals(self, close: float) -> tuple[bool, bool, bool]:
        """Update the rolling state and return long, short, and exit flags."""
        self.bands.update(close)
        long_entry = self._crossed(
            self._previous_close,
            self._previous_lower,
            close,
            self.bands.lower,
        )
        short_entry = self._crossed(
            self._previous_close,
            self._previous_upper,
            close,
            self.bands.upper,
        )
        exit_signal = self._crossed(
            self._previous_close,
            self._previous_middle,
            close,
            self.bands.middle,
        )
        self._previous_close = close
        self._previous_upper = self.bands.upper
        self._previous_lower = self.bands.lower
        self._previous_middle = self.bands.middle
        return long_entry, short_entry, exit_signal

    @staticmethod
    def _crossed(
        previous_source: float | None,
        previous_level: float | None,
        source: float,
        level: float | None,
    ) -> bool:
        """Return whether two series crossed in either direction."""
        if previous_source is None or previous_level is None or level is None:
            return False
        crossed_up = source > level and previous_source <= previous_level
        crossed_down = source < level and previous_source >= previous_level
        return crossed_up or crossed_down

    @staticmethod
    def _bar_year(bar: Bar) -> int:
        """Return the UTC year from a Nautilus nanosecond event timestamp."""
        from datetime import UTC
        from datetime import datetime

        return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC).year

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bands.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._previous_middle = None
        self._exit_pending = False
        self._deferred_entry = None

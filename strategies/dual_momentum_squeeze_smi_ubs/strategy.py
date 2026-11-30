from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "dual-momentum-squeeze-smi-ubs"


class DualMomentumSqueezeSmiUbsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the two-hour short-only FMZ migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    smi_length: PositiveInt = 20
    smi_smoothing: PositiveInt = 5
    ultimate_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 2.5
    take_profit_pct: PositiveFloat = 0.4
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _SignalState:
    """Maintain the exact rolling series used by the Pine source."""

    def __init__(self, smi_length: int, smi_smoothing: int, ultimate_length: int) -> None:
        self._smi_length = smi_length
        self._smi_smoothing = smi_smoothing
        self._ultimate_length = ultimate_length
        self._highs: deque[float] = deque(maxlen=smi_length)
        self._lows: deque[float] = deque(maxlen=smi_length)
        self._closes: deque[float] = deque(maxlen=max(smi_length, ultimate_length))
        self._raw_smi: deque[float] = deque(maxlen=smi_smoothing)
        self._smoothed_smi: deque[float] = deque(maxlen=smi_smoothing)
        self._previous_momentum: float | None = None
        self._previous_close: float | None = None
        self._previous_average: float | None = None

    def update(self, high: float, low: float, close: float) -> bool:
        """Update source series and return the strict short-entry condition."""
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        average = None
        if len(self._closes) >= self._ultimate_length:
            values = list(self._closes)[-self._ultimate_length :]
            average = sum(values) / self._ultimate_length

        momentum = None
        if len(self._highs) >= self._smi_length:
            lowest = min(self._lows)
            highest = max(self._highs)
            self._raw_smi.append((close - lowest) - (highest - close))
            if len(self._raw_smi) >= self._smi_smoothing:
                smi = sum(self._raw_smi) / self._smi_smoothing
                self._smoothed_smi.append(smi)
                if len(self._smoothed_smi) >= self._smi_smoothing:
                    momentum = sum(self._smoothed_smi) / self._smi_smoothing

        short_signal = self.short_condition(
            momentum,
            self._previous_momentum,
            close,
            average,
            self._previous_close,
            self._previous_average,
        )
        if momentum is not None:
            self._previous_momentum = momentum
        if average is not None:
            self._previous_average = average
        self._previous_close = close
        return short_signal

    @staticmethod
    def short_condition(
        momentum: float | None,
        previous_momentum: float | None,
        close: float,
        average: float | None,
        previous_close: float | None,
        previous_average: float | None,
    ) -> bool:
        """Return true for falling momentum and a strict close/SMA crossunder."""
        if (
            momentum is None
            or previous_momentum is None
            or average is None
            or previous_close is None
            or previous_average is None
        ):
            return False
        return momentum < previous_momentum and close < average and previous_close >= previous_average

    def reset(self) -> None:
        """Clear every rolling and lagged source value."""
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_smi.clear()
        self._smoothed_smi.clear()
        self._previous_momentum = None
        self._previous_close = None
        self._previous_average = None


class DualMomentumSqueezeSmiUbsStrategy(Strategy):
    """Enter short on the combined source signal and attach fixed exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-contract order maps to
    ``order_fraction``). The source resting reduce-only take-profit and stop orders are
    kept; a completed bar whose high reaches the same stop level (from the actual average
    entry) also latches a reduce-only close (cancel open orders, keep closing) until
    actually flat with nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, bar-close stop backup and
    exit latch.
    """

    def __init__(self, config: DualMomentumSqueezeSmiUbsStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._signals = _SignalState(config.smi_length, config.smi_smoothing, config.ultimate_length)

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        short_signal = self._update_signal(bar)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if in_position and not self._exit_pending and self._stop_hit(bar.high.as_double()):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if not short_signal or in_position:
            return
        if self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self._has_pending():
            return
        self._submit_short_entry(bar.close.as_double())

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float) -> bool:
        """Bar-close backup of the source stop, from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return high * 100.0 >= entry * (100.0 + float(self.config.stop_loss_pct))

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

    def _update_signal(self, bar: Bar) -> bool:
        """Feed one completed bar into the source indicator state."""
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _submit_short_entry(self, price: float) -> None:
        """Submit the source market short while flat, sized by the managed decision."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_position_opened(self, event) -> None:
        """Attach reduce-only take-profit and stop orders at the fill average."""
        if (
            self.instrument is None
            or event.instrument_id != self.config.instrument_id
            or self._exit_pending
        ):
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return
        position = positions[0]
        target, stop = self.exit_prices(float(position.avg_px_open), self.config.take_profit_pct, self.config.stop_loss_pct)
        take_profit = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=position.quantity,
            price=self.instrument.make_price(target),
            reduce_only=True,
        )
        stop_loss = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=position.quantity,
            trigger_price=self.instrument.make_price(stop),
            reduce_only=True,
        )
        self.submit_order(take_profit, position_id=position.id)
        self.submit_order(stop_loss, position_id=position.id)

    def on_position_closed(self, event) -> None:
        """Cancel the sibling protective order after either exit closes the short."""
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

    @staticmethod
    def exit_prices(entry_price: float, take_profit_pct: float, stop_loss_pct: float) -> tuple[float, float]:
        """Return the source short limit and stop prices from an average fill."""
        return (
            entry_price * (1.0 - take_profit_pct / 100.0),
            entry_price * (1.0 + stop_loss_pct / 100.0),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False

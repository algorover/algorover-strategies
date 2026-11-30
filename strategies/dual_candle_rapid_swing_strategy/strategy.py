from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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


STRATEGY_SLUG = "dual-candle-rapid-swing-strategy"


@dataclass(frozen=True)
class SignalDecision:
    """Describe the entry and named-position exits requested by one source bar."""

    entry: str | None
    close_long: bool
    close_short: bool


class NegativeVolumeOscillator:
    """Calculate the FMZ NVI, EMA, and rolling-range oscillator bar by bar."""

    def __init__(self, ema_period: int, range_period: int) -> None:
        self.alpha = 2.0 / (ema_period + 1.0)
        self.range_values: deque[float] = deque(maxlen=range_period)
        self.previous_close: float | None = None
        self.previous_volume: float | None = None
        self.nvi = 0.0
        self.ema: float | None = None

    def update(self, close: float, volume: float) -> float | None:
        """Return the normalized oscillator, or ``None`` while its range is zero."""
        if self.previous_close is not None and self.previous_volume is not None:
            if volume < self.previous_volume and self.previous_close != 0.0:
                self.nvi += (close - self.previous_close) / self.previous_close

        if self.ema is None:
            self.ema = self.nvi
        else:
            self.ema = self.alpha * self.nvi + (1.0 - self.alpha) * self.ema

        self.previous_close = close
        self.previous_volume = volume
        self.range_values.append(self.ema)
        width = max(self.range_values) - min(self.range_values)
        if width == 0.0:
            return None
        return (self.nvi - self.ema) * 100.0 / width


class DualCandleSignalEngine:
    """Preserve the source crossover entries and its two-bar activation lifecycle."""

    def __init__(self, ema_period: int, range_period: int, holding_bars: int) -> None:
        self.oscillator = NegativeVolumeOscillator(ema_period, range_period)
        self.holding_bars = holding_bars
        self.previous_value: float | None = None
        self.long_history: deque[bool] = deque(maxlen=holding_bars)
        self.short_history: deque[bool] = deque(maxlen=holding_bars)

    def update(self, close: float, volume: float) -> SignalDecision:
        """Update the indicator and return the orders implied by the completed bar."""
        return self.update_from_oscillator(self.oscillator.update(close, volume))

    def update_from_oscillator(self, value: float | None) -> SignalDecision:
        """Advance the source state using a precomputed oscillator observation."""
        long_entry = value is not None and self.previous_value is not None and value > 0.0 > self.previous_value
        short_entry = value is not None and self.previous_value is not None and value < 0.0 < self.previous_value
        close_long = len(self.long_history) == self.holding_bars and self.long_history[0]
        close_short = len(self.short_history) == self.holding_bars and self.short_history[0]

        long_active = self.long_history[-1] if self.long_history else False
        short_active = self.short_history[-1] if self.short_history else False
        if long_entry:
            long_active = True
        if short_entry:
            short_active = True
        if close_long:
            long_active = False
        if close_short:
            short_active = False
        self.long_history.append(long_active)
        self.short_history.append(short_active)
        self.previous_value = value

        entry = "LONG" if long_entry else "SHORT" if short_entry else None
        return SignalDecision(entry=entry, close_long=close_long, close_short=close_short)


class DualCandleRapidSwingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 426365 dual-candle rapid swing strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 15
    range_period: PositiveInt = 90
    holding_bars: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualCandleRapidSwing(Strategy):
    """Faithful daily-bar migration of FMZ strategy 426365.

    Strategy Refactor V3 (2026-09-25): openings are sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot, replacing the
    balance-based ``allocation_pct`` (100 percent) with ``order_fraction`` 1.0 of
    ``initial_capital`` x ``leverage``. A reversal closes the open position reduce-only
    first and opens the new side only in ``on_position_closed`` once flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualCandleRapidSwingConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source one-day timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signals = DualCandleSignalEngine(
            ema_period=config.ema_period,
            range_period=config.range_period,
            holding_bars=config.holding_bars,
        )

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
        decision = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        should_close = (decision.close_long and is_long) or (decision.close_short and is_short)
        if should_close:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        if decision.entry is None:
            return
        same_side = (decision.entry == "LONG" and is_long) or (decision.entry == "SHORT" and is_short)
        if same_side:
            return
        side = OrderSide.BUY if decision.entry == "LONG" else OrderSide.SELL
        if should_close:
            # The opposite side is already closing; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            return
        self._open(side, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Return the entry and exit actions produced by one completed source bar."""
        return self.signals.update(close=bar.close.as_double(), volume=bar.volume.as_double())

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self._exit_pending = False
        self._deferred_entry = None
        self.signals = DualCandleSignalEngine(
            ema_period=self.config.ema_period,
            range_period=self.config.range_period,
            holding_bars=self.config.holding_bars,
        )

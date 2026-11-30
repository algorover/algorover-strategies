from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class OscillatorValue:
    """Return the bullish, bearish, and signal components for one completed bar."""

    bull: float
    bear: float
    signal: float


class AndeanEnvelope:
    """Maintain the four recursive envelopes used by the Andean Oscillator."""

    def __init__(self, length: int, signal_length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.signal_ema = ExponentialMovingAverage(signal_length)
        self.up1 = 0.0
        self.up2 = 0.0
        self.dn1 = 0.0
        self.dn2 = 0.0
        self.has_value = False

    def update(self, open_price: float, close_price: float) -> OscillatorValue:
        """Update from one OHLC bar and return all three oscillator components."""
        close_squared = close_price * close_price
        open_squared = open_price * open_price

        if not self.has_value:
            # PineScript nz() seeds every recursive series from the first close.
            self.up1 = close_price
            self.up2 = close_squared
            self.dn1 = close_price
            self.dn2 = close_squared
            self.has_value = True
        else:
            self.up1 = max(
                close_price,
                open_price,
                self.up1 + (close_price - self.up1) * self.alpha,
            )
            self.up2 = max(
                close_squared,
                open_squared,
                self.up2 + (close_squared - self.up2) * self.alpha,
            )
            self.dn1 = min(
                close_price,
                open_price,
                self.dn1 + (close_price - self.dn1) * self.alpha,
            )
            self.dn2 = min(
                close_squared,
                open_squared,
                self.dn2 + (close_squared - self.dn2) * self.alpha,
            )

        # Clamp only floating-point residue; the analytical variances are non-negative.
        bull = math.sqrt(max(0.0, self.dn2 - self.dn1 * self.dn1))
        bear = math.sqrt(max(0.0, self.up2 - self.up1 * self.up1))
        self.signal_ema.update_raw(max(bull, bear))
        return OscillatorValue(bull=bull, bear=bear, signal=self.signal_ema.value)

    def reset(self) -> None:
        """Clear recursive state so the next bar is seeded as a first bar."""
        self.signal_ema.reset()
        self.up1 = 0.0
        self.up2 = 0.0
        self.dn1 = 0.0
        self.dn2 = 0.0
        self.has_value = False


def signal_direction(value: OscillatorValue) -> OrderSide | None:
    """Map the original strict bull-versus-bear comparison to an order side."""
    if value.bull > value.bear:
        return OrderSide.BUY
    if value.bear > value.bull:
        return OrderSide.SELL
    return None


class AndeanOscillatorStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based Andean Oscillator strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 50
    signal_length: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 3


class AndeanOscillatorStrategy(Strategy):
    """Migrate FMZ 482454 with strict bidirectional signals and no pyramiding."""

    def __init__(self, config: AndeanOscillatorStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction cannot exceed 1")

        self.instrument: Instrument | None = None
        self.oscillator = AndeanEnvelope(config.length, config.signal_length)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        value = self._update_state(bar)
        side = signal_direction(value)
        if side is None or self._has_pending_orders() or self._already_on_side(side):
            return

        self._enter_or_reverse(side, bar.close.as_double())

    def _update_state(self, bar: Bar) -> OscillatorValue:
        return self.oscillator.update(bar.open.as_double(), bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _already_on_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _enter_or_reverse(self, side: OrderSide, close_price: float) -> None:
        """Submit one netting order sized to open or reverse a 100%-equity position."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close_price)
            net_position = float(self.portfolio.net_position(self.config.instrument_id))
            reverses_position = (side == OrderSide.BUY and net_position < 0.0) or (side == OrderSide.SELL and net_position > 0.0)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=close_price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if reverses_position else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=close_price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="andean-oscillator", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="andean-oscillator", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.oscillator.reset()

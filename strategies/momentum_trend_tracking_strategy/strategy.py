from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "momentum-trend-tracking-strategy"
MIN_STOP_LOSS_PCT = 0.1


class PineWilderRsi:
    """Calculate Pine v4 RSI using Wilder's moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.reset()

    def update(self, value: float) -> float | None:
        """Consume one value and return RSI after the seed window is complete."""
        if self._previous is None:
            self._previous = value
            return None

        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return None
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period

        if self._average_gain == 0.0 and self._average_loss == 0.0:
            return 50.0
        if self._average_loss == 0.0:
            return 100.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None


class KwanNrpCalculator:
    """Reproduce the FMZ Pine KNRP calculation and return its slope signal."""

    def __init__(
        self,
        momentum_length: int,
        rsi_length: int,
        stochastic_length: int,
        nrp_length: int,
        reverse: bool,
    ) -> None:
        self.momentum_length = momentum_length
        self.rsi_length = rsi_length
        self.stochastic_length = stochastic_length
        self.nrp_length = nrp_length
        self.reverse = reverse
        self._rsi = PineWilderRsi(rsi_length)
        self.reset()

    def update(self, open_price: float, high: float, low: float, close: float) -> int:
        """Return 1 for long, -1 for short, or 0 for flat after one completed bar."""
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        rsi = self._rsi.update(open_price)

        if len(self._closes) <= self.momentum_length or rsi is None:
            return self._signal_from_average(0.0)

        historical_close = self._closes[-self.momentum_length - 1]
        if historical_close == 0.0:
            return self._signal_from_average(0.0)
        momentum = close / historical_close * 100.0
        if momentum == 0.0:
            return self._signal_from_average(0.0)

        highest = max(self._highs)
        lowest = min(self._lows)
        price_range = highest - lowest
        stochastic = (
            100.0 * (open_price - lowest) / price_range
            if price_range != 0.0
            else math.nan
        )
        self._values.append(stochastic * rsi / momentum)

        average = 0.0
        if len(self._values) > self.nrp_length:
            window = self._values[-self.nrp_length :]
            average = sum(window) / self.nrp_length
        return self._signal_from_average(average)

    def _signal_from_average(self, average: float) -> int:
        signal = 0
        if self._previous_average is not None:
            if average > self._previous_average:
                signal = 1
            elif average < self._previous_average:
                signal = -1
        self._previous_average = average
        return -signal if self.reverse else signal

    def reset(self) -> None:
        self._closes: deque[float] = deque(maxlen=self.momentum_length + 1)
        self._highs: deque[float] = deque(maxlen=self.stochastic_length)
        self._lows: deque[float] = deque(maxlen=self.stochastic_length)
        # Pine initializes the source array with one na element.
        self._values: list[float] = [math.nan]
        self._previous_average: float | None = None
        self._rsi.reset()


class MomentumTrendTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 9
    rsi_length: PositiveInt = 9
    stochastic_length: PositiveInt = 9
    nrp_length: PositiveInt = 2
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class MomentumTrendTrackingStrategy(Strategy):
    """Trade the daily slope of the FMZ Kwan NRP composite indicator.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. A flat
    slope closes the position (source behaviour). The source defines no loss exit; a
    percent stop from the actual average entry (``stop_loss_pct``) is checked on
    completed bars and latches until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MomentumTrendTrackingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.stochastic_length) != 9:
            raise ValueError("stochastic_length must remain 9 to match the FMZ source")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._calculator = KwanNrpCalculator(
            momentum_length=int(config.momentum_length),
            rsi_length=int(config.rsi_length),
            stochastic_length=int(config.stochastic_length),
            nrp_length=int(config.nrp_length),
            reverse=config.reverse,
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if signal > 0 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal < 0 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
        elif signal == 0 and (is_long or is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> int:
        return self._calculator.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._calculator.reset()
        self._exit_pending = False
        self._deferred_entry = None

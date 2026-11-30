from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "modified-directional-movement-index-strategy"


class _WilderRma:
    """Maintain Pine-compatible Wilder smoothing after an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _ModifiedDmiOscillator:
    """Calculate the FMZ oscillator and return ``(value, long, short)``."""

    def __init__(self, length: int, smoothing_length: int) -> None:
        self.length = length
        self.smoothing_length = smoothing_length
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._previous_highest: float | None = None
        self._previous_lowest: float | None = None
        self._previous_close: float | None = None
        self._true_range = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._last_plus_di = 0.0
        self._last_minus_di = 0.0
        self._ema: float | None = None
        self._previous_result: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, bool, bool]:
        self._highs.append(high)
        self._lows.append(low)
        highest = max(self._highs)
        lowest = min(self._lows)

        if self._previous_highest is None or self._previous_close is None:
            self._true_range.update(high - low)
            self._plus.update(0.0)
            self._minus.update(0.0)
            self._previous_highest = highest
            self._previous_lowest = lowest
            self._previous_close = close
            return None, False, False

        up = highest - self._previous_highest
        down = self._previous_lowest - lowest
        true_range = max(high - low, abs(high - self._previous_close), abs(low - self._previous_close))
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0

        smoothed_tr = self._true_range.update(true_range)
        smoothed_plus = self._plus.update(plus_dm)
        smoothed_minus = self._minus.update(minus_dm)
        self._previous_highest = highest
        self._previous_lowest = lowest
        self._previous_close = close
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None:
            return None, False, False

        if smoothed_tr != 0.0:
            self._last_plus_di = 100.0 * smoothed_plus / smoothed_tr
            self._last_minus_di = 100.0 * smoothed_minus / smoothed_tr
        raw_result = self._last_plus_di - self._last_minus_di

        alpha = 2.0 / (self.smoothing_length + 1.0)
        self._ema = raw_result if self._ema is None else alpha * raw_result + (1.0 - alpha) * self._ema
        previous = self._previous_result
        self._previous_result = self._ema
        if previous is None:
            return self._ema, False, False
        long_signal = self._ema > 0.0 and self._ema > previous
        short_signal = self._ema < 0.0 and self._ema < previous
        return self._ema, long_signal, short_signal

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._previous_highest = None
        self._previous_lowest = None
        self._previous_close = None
        self._true_range.reset()
        self._plus.reset()
        self._minus.reset()
        self._last_plus_di = 0.0
        self._last_minus_di = 0.0
        self._ema = None
        self._previous_result = None


class ModifiedDirectionalMovementIndexStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 9
    smoothing_length: PositiveInt = 9
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ModifiedDirectionalMovementIndexStrategy(Strategy):
    """Trade the slope and sign of the EMA-smoothed modified DMI.

    The FMZ source uses changes in rolling highest highs and lowest lows, not
    ordinary one-bar directional movement. A positive rising oscillator holds
    long exposure; a negative falling oscillator closes long exposure and may
    hold short exposure when ``allow_short`` is enabled.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    10,000-USDT order notional). An opposite signal closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source has no loss exit,
    so ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position record
    is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: ModifiedDirectionalMovementIndexStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._oscillator = _ModifiedDmiOscillator(
            length=int(config.length),
            smoothing_length=int(config.smoothing_length),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        _, long_signal, short_signal = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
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
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_signal:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
            return

        if short_signal:
            if is_long:
                if self.config.allow_short:
                    self._flip(OrderSide.SELL, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.allow_short and not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[float | None, bool, bool]:
        return self._oscillator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._oscillator.reset()
        self._exit_pending = False
        self._deferred_entry = None

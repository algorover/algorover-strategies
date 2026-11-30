from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-rsi-momentum"


def _stop_breached(
    entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Return True when a completed bar breaches the percent stop from the actual entry.

    Compared scaled by 100 so an exact touch is not missed through float rounding; an
    unknown entry fails closed (exit rather than hold unprotected).
    """
    if entry is None:
        return True
    if is_long:
        return low * 100.0 <= entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= entry * (100.0 + stop_loss_pct)


class _WilderRma:
    """Calculate Pine-compatible Wilder smoothing with an SMA seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _PineRsi:
    """Calculate RSI from separate Wilder averages of gains and losses."""

    def __init__(self, period: int) -> None:
        self._gains = _WilderRma(period)
        self._losses = _WilderRma(period)
        self._previous_close: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""

    return previous_fast <= previous_slow and fast > slow


def crossunder(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""

    return previous_fast >= previous_slow and fast < slow


def signal_from_values(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> OrderSide | None:
    """Apply the source crossover and RSI conditions without changing direction."""

    if crossover(previous_fast, previous_slow, fast, slow) and rsi < rsi_overbought:
        return OrderSide.BUY
    if crossunder(previous_fast, previous_slow, fast, slow) and rsi > rsi_oversold:
        return OrderSide.SELL
    return None


class DualMovingAverageCrossoverRsiMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 22
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageCrossoverRsiMomentum(Strategy):
    """Reverse between long and short positions on EMA crosses filtered by RSI.

    A bullish cross enters or reverses long only below the overbought threshold.
    A bearish cross enters or reverses short only above the oversold threshold.
    The source defines no independent stop-loss or take-profit behavior.

    Strategy Refactor V3: the source full-balance sizing (plus the open position
    added onto one netting reversal order) is replaced by the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A cross closes the
    opposite position reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with nothing pending. V3 adds ``stop_loss_pct``
    from the actual average entry price, checked on completed bars, with a
    persistent reduce-only exit latch.
    """

    def __init__(self, config: DualMovingAverageCrossoverRsiMomentumConfig) -> None:
        super().__init__(config)
        if int(config.fast_length) >= int(config.slow_length):
            raise ValueError("fast_length must be less than slow_length")
        if not 0.0 <= float(config.rsi_oversold) < float(config.rsi_overbought) <= 100.0:
            raise ValueError("RSI thresholds must be ordered within 0 and 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_length))
        self._rsi = _PineRsi(int(config.rsi_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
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
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        if (signal == OrderSide.BUY and is_long) or (signal == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (signal, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(signal, close)

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        return _stop_breached(
            self._entry_reference(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _advance(self, bar: Bar) -> OrderSide | None:
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        rsi = self._rsi.update(close)
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._previous_fast = fast
        self._previous_slow = slow
        if previous_fast is None or previous_slow is None or rsi is None:
            return None
        return signal_from_values(
            previous_fast,
            previous_slow,
            fast,
            slow,
            rsi,
            float(self.config.rsi_overbought),
            float(self.config.rsi_oversold),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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

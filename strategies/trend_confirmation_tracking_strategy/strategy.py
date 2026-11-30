from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-confirmation-tracking-strategy"


_NANOSECONDS_PER_DAY = 86_400_000_000_000


class _PineEma:
    """Calculate a Pine-style EMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _PineRma:
    """Calculate a Pine-style RMA with an SMA seed."""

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
        self.value = (value + (self.length - 1) * self.value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _SessionVwap:
    """Calculate session VWAP and reset at each UTC trading day boundary."""

    def __init__(self) -> None:
        self._session: int | None = None
        self._price_volume = 0.0
        self._volume = 0.0

    def update(self, *, source: float, volume: float, ts_event: int) -> float | None:
        session = ts_event // _NANOSECONDS_PER_DAY
        if session != self._session:
            self._session = session
            self._price_volume = 0.0
            self._volume = 0.0
        self._price_volume += source * volume
        self._volume += volume
        if self._volume <= 0.0:
            return None
        return self._price_volume / self._volume

    def reset(self) -> None:
        self._session = None
        self._price_volume = 0.0
        self._volume = 0.0


class TrendConfirmationTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 439956."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    factor: PositiveFloat = 3.0
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    # The Pine source calculates these values but never attaches them to an exit order.
    stop_loss_range: PositiveFloat = 2.0
    trail_offset: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0734
    warmup_days: PositiveInt = 2


class TrendConfirmationTrackingStrategy(Strategy):
    """Track the FMZ MACD, Supertrend direction, and session VWAP conditions.

    V3: the source fixed one-unit order is mapped to ``order_fraction`` of
    ``initial_capital`` x ``leverage`` (1 HYPE x median daily close 61.146 USDT over
    2026-05-22..2026-08-20 / 1000 USDT) under the Runtime exposure cap. A reversal closes
    reduce-only first and opens the new side once flat. ``stop_loss_pct`` (not in the
    source) exits from the actual average fill with a reduce-only latch.
    """

    def __init__(self, config: TrendConfirmationTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ema = _PineEma(config.fast_length)
        self._slow_ema = _PineEma(config.slow_length)
        self._signal_ema = _PineEma(config.signal_length)
        self._atr = _PineRma(config.atr_period)
        self._vwap = _SessionVwap()
        self._previous_close: float | None = None
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._previous_supertrend: float | None = None
        self._final_upper: float | None = None
        self._final_lower: float | None = None
        self._supertrend_direction: int | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        """Update all source indicators and optionally act on the completed bar."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        macd, signal, direction, vwap = self._update_indicators(
            high=high,
            low=low,
            close=close,
            volume=volume,
            ts_event=bar.ts_event,
        )
        if not trade:
            self._remember_macd(macd, signal)
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._remember_macd(macd, signal)
                return
            is_long = is_short = False
        if macd is None or signal is None or direction is None or vwap is None or self._has_pending():
            self._remember_macd(macd, signal)
            return

        long_entry, short_entry, exit_long, exit_short = self._signals(
            close=close,
            macd=macd,
            signal=signal,
            previous_macd=self._previous_macd,
            previous_signal=self._previous_signal,
            supertrend_direction=direction,
            vwap=vwap,
        )
        side = None
        closing = False
        if long_entry and not is_long:
            side = OrderSide.BUY
            closing = is_short
        elif short_entry and not is_short:
            side = OrderSide.SELL
            closing = is_long
        elif (is_long and exit_long) or (is_short and exit_short):
            closing = True
        if closing:
            # Close first; the reversal side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
        elif side is not None:
            self._enter(side, close)
        self._remember_macd(macd, signal)

    def _update_indicators(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        ts_event: int,
    ) -> tuple[float | None, float | None, int | None, float | None]:
        """Return MACD, signal, Pine Supertrend direction, and session VWAP."""
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self._signal_ema.update(macd)

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        atr = self._atr.update(true_range)
        direction = self._update_supertrend(high=high, low=low, close=close, atr=atr)
        typical_price = (high + low + close) / 3.0
        vwap = self._vwap.update(source=typical_price, volume=volume, ts_event=ts_event)
        self._previous_close = close
        return macd, signal, direction, vwap

    def _update_supertrend(
        self,
        *,
        high: float,
        low: float,
        close: float,
        atr: float | None,
    ) -> int | None:
        """Update Pine Supertrend and return 1 for downtrend or -1 for uptrend."""
        if atr is None:
            return None
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.config.factor * atr
        basic_lower = midpoint - self.config.factor * atr
        previous_upper = self._final_upper
        previous_lower = self._final_lower
        previous_close = self._previous_close

        if previous_upper is None or previous_close is None or previous_close > previous_upper:
            final_upper = basic_upper
        else:
            final_upper = min(basic_upper, previous_upper)
        if previous_lower is None or previous_close is None or previous_close < previous_lower:
            final_lower = basic_lower
        else:
            final_lower = max(basic_lower, previous_lower)

        if self._supertrend_direction is None or previous_upper is None:
            direction = 1
        elif self._previous_supertrend == previous_upper:
            direction = -1 if close > final_upper else 1
        else:
            direction = 1 if close < final_lower else -1

        self._final_upper = final_upper
        self._final_lower = final_lower
        self._supertrend_direction = direction
        self._previous_supertrend = final_lower if direction < 0 else final_upper
        return direction

    @staticmethod
    def _signals(
        *,
        close: float,
        macd: float,
        signal: float,
        previous_macd: float | None,
        previous_signal: float | None,
        supertrend_direction: int,
        vwap: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Return long entry, short entry, long exit, and short exit flags."""
        exit_long = (
            previous_macd is not None
            and previous_signal is not None
            and macd < signal
            and previous_macd >= previous_signal
        )
        exit_short = (
            previous_macd is not None
            and previous_signal is not None
            and macd > signal
            and previous_macd <= previous_signal
        )
        return (
            supertrend_direction > 0 and macd > signal and close > vwap,
            supertrend_direction < 0 and macd < signal and close < vwap,
            exit_long,
            exit_short,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _remember_macd(self, macd: float | None, signal: float | None) -> None:
        if macd is not None and signal is not None:
            self._previous_macd = macd
            self._previous_signal = signal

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for indicator in (self._fast_ema, self._slow_ema, self._signal_ema, self._atr, self._vwap):
            indicator.reset()
        self._previous_close = None
        self._previous_macd = None
        self._previous_signal = None
        self._previous_supertrend = None
        self._final_upper = None
        self._final_lower = None
        self._supertrend_direction = None

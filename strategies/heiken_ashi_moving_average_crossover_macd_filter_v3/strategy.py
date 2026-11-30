from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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



STRATEGY_SLUG = "heiken-ashi-moving-average-crossover-macd-filter-v3"


@dataclass(frozen=True)
class SignalState:
    fast_ma: float
    slow_ma: float
    previous_fast_ma: float
    previous_slow_ma: float
    macd: float
    macd_signal: float

    def direction(self, macd_filter: bool) -> int:
        crossed_up = self.fast_ma > self.slow_ma and self.previous_fast_ma <= self.previous_slow_ma
        crossed_down = self.fast_ma < self.slow_ma and self.previous_fast_ma >= self.previous_slow_ma
        if crossed_up and (not macd_filter or self.macd > self.macd_signal):
            return 1
        if crossed_down and (not macd_filter or self.macd < self.macd_signal):
            return -1
        return 0


class _Ema:
    """Pine-compatible EMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


@dataclass(frozen=True)
class _Ohlc:
    open: float
    high: float
    low: float
    close: float


class _HeikinAshiAggregator:
    """Aggregate close-stamped base bars and emit completed Heikin-Ashi bars."""

    def __init__(self, timeframe_minutes: int) -> None:
        self.timeframe_minutes = timeframe_minutes
        self._bucket: int | None = None
        self._ohlc: _Ohlc | None = None
        self._previous_open: float | None = None
        self._previous_close: float | None = None

    def update(self, bar: Bar) -> _Ohlc | None:
        duration_ns = self.timeframe_minutes * 60 * 1_000_000_000
        bucket = (int(bar.ts_event) - 1) // duration_ns
        current = _Ohlc(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if self._bucket is None or bucket != self._bucket:
            self._bucket = bucket
            self._ohlc = current
        else:
            assert self._ohlc is not None
            self._ohlc = _Ohlc(
                open=self._ohlc.open,
                high=max(self._ohlc.high, current.high),
                low=min(self._ohlc.low, current.low),
                close=current.close,
            )
        if int(bar.ts_event) % duration_ns != 0:
            return None
        assert self._ohlc is not None
        raw = self._ohlc
        ha_close = (raw.open + raw.high + raw.low + raw.close) / 4.0
        if self._previous_open is None or self._previous_close is None:
            ha_open = (raw.open + raw.close) / 2.0
        else:
            ha_open = (self._previous_open + self._previous_close) / 2.0
        self._previous_open = ha_open
        self._previous_close = ha_close
        return _Ohlc(
            open=ha_open,
            high=max(raw.high, ha_open, ha_close),
            low=min(raw.low, ha_open, ha_close),
            close=ha_close,
        )


class HeikenAshiMovingAverageCrossoverMacdFilterV3Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    candle_timeframe_minutes: PositiveInt = 60
    candle_shift: int = 1
    ema_timeframe_minutes: PositiveInt = 180
    ema_timeframe_shift: int = 0
    fast_ma_length: PositiveInt = 1
    fast_ma_shift: int = 1
    slow_ma_length: PositiveInt = 30
    slow_ma_shift: int = 1
    macd_filter: bool = False
    macd_timeframe_minutes: PositiveInt = 15
    macd_shift: int = 1
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class HeikenAshiMovingAverageCrossoverMacdFilterV3(Strategy):
    """Multi-timeframe Heikin-Ashi EMA crossover with an optional MACD gate.

    FMZ strategy 430121 evaluates signals each hour from 15-minute source bars.
    The fast series is an EMA of shifted 180-minute Heikin-Ashi closes, while
    the slow series is an EMA of shifted 60-minute Heikin-Ashi closes. Opposite
    signals reverse the net position. The source defines no stop or take profit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    opens the new side on a later bar only once the account is flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat and drops any pending
    reversal.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: HeikenAshiMovingAverageCrossoverMacdFilterV3Config) -> None:
        super().__init__(config)
        self._validate_config(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._candle_ha = _HeikinAshiAggregator(int(config.candle_timeframe_minutes))
        self._ema_ha = _HeikinAshiAggregator(int(config.ema_timeframe_minutes))
        self._macd_ha = _HeikinAshiAggregator(int(config.macd_timeframe_minutes))
        history_size = max(
            config.candle_shift + config.slow_ma_shift + 2,
            config.ema_timeframe_shift + 2,
            config.fast_ma_shift + 2,
            config.macd_shift + 2,
        )
        self._candle_closes: deque[float] = deque(maxlen=history_size)
        self._ema_closes: deque[float] = deque(maxlen=history_size)
        self._ema_samples: deque[float] = deque(maxlen=history_size)
        self._macd_values: deque[tuple[float, float]] = deque(maxlen=history_size)
        self._fast = _Ema(int(config.fast_ma_length))
        self._slow = _Ema(int(config.slow_ma_length))
        self._macd_fast = _Ema(12)
        self._macd_slow = _Ema(26)
        self._macd_signal = _Ema(9)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._pending_direction = 0
        self._exit_pending = False

    @staticmethod
    def _validate_config(config: HeikenAshiMovingAverageCrossoverMacdFilterV3Config) -> None:
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for name in (
            "candle_shift",
            "ema_timeframe_shift",
            "fast_ma_shift",
            "slow_ma_shift",
            "macd_shift",
        ):
            if getattr(config, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        base_minutes = 15
        for name in ("candle_timeframe_minutes", "ema_timeframe_minutes", "macd_timeframe_minutes"):
            if int(getattr(config, name)) % base_minutes != 0:
                raise ValueError(f"{name} must be a multiple of 15")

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._pending_direction = 0
            if self._latch_exit(in_position):
                return
        self._resume_reversal(bar.close.as_double())
        if state is None:
            return
        direction = state.direction(self.config.macd_filter)
        if direction != 0:
            self._apply_signal(direction, bar.close.as_double())

    def _advance(self, bar: Bar) -> SignalState | None:
        macd_ha = self._macd_ha.update(bar)
        if macd_ha is not None:
            fast = self._macd_fast.update(macd_ha.close)
            slow = self._macd_slow.update(macd_ha.close)
            if fast is not None and slow is not None:
                macd = fast - slow
                signal = self._macd_signal.update(macd)
                if signal is not None:
                    self._macd_values.append((macd, signal))

        ema_ha = self._ema_ha.update(bar)
        if ema_ha is not None:
            self._ema_closes.append(ema_ha.close)

        candle_ha = self._candle_ha.update(bar)
        if candle_ha is None:
            return None
        self._candle_closes.append(candle_ha.close)

        ema_close = self._shifted(self._ema_closes, self.config.ema_timeframe_shift)
        if ema_close is not None:
            self._ema_samples.append(ema_close)
        fast_input = self._shifted(self._ema_samples, self.config.fast_ma_shift)
        slow_security = self._shifted(self._candle_closes, self.config.candle_shift)
        if fast_input is None or slow_security is None:
            return None
        slow_samples = list(self._candle_closes)
        security_index = len(slow_samples) - 1 - self.config.candle_shift - self.config.slow_ma_shift
        if security_index < 0:
            return None
        slow_input = slow_samples[security_index]
        fast_value = self._fast.update(fast_input)
        slow_value = self._slow.update(slow_input)
        macd_pair = self._shifted(self._macd_values, self.config.macd_shift)
        if fast_value is None or slow_value is None or macd_pair is None:
            return None
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._previous_fast = fast_value
        self._previous_slow = slow_value
        if previous_fast is None or previous_slow is None:
            return None
        return SignalState(
            fast_ma=fast_value,
            slow_ma=slow_value,
            previous_fast_ma=previous_fast,
            previous_slow_ma=previous_slow,
            macd=macd_pair[0],
            macd_signal=macd_pair[1],
        )

    @staticmethod
    def _shifted(values, shift: int):
        if len(values) <= shift:
            return None
        return values[-1 - shift]

    def _resume_reversal(self, price: float) -> None:
        if self._pending_direction == 0 or self._has_pending():
            return
        if self._is_flat():
            direction = self._pending_direction
            self._pending_direction = 0
            self._enter(OrderSide.BUY if direction > 0 else OrderSide.SELL, price)

    def _apply_signal(self, direction: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        opposite = (direction > 0 and is_short) or (direction < 0 and is_long)
        if opposite:
            # Close first; the new side opens on a later bar once actually flat.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pending_direction = direction
            return
        if not is_long and not is_short and not self._has_pending():
            self._enter(OrderSide.BUY if direction > 0 else OrderSide.SELL, price)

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._pending_direction = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

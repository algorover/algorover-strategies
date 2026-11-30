from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _SignalSnapshot:
    """Indicator state after one completed bar."""

    basis: float
    long_entry: bool
    short_entry: bool
    basis_crossed: bool


class _WilderAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _SignalEngine:
    """Reproduces the Pine indicators and their completed-bar crossover rules."""

    def __init__(
        self,
        *,
        donchian_length: int,
        lwti_period: int,
        smooth_lwti: bool,
        lwti_smoothing_type: str,
        lwti_smoothing_period: int,
        volume_ma_period: int,
        use_donchian: bool,
        use_lwti: bool,
        use_volume: bool,
    ) -> None:
        if lwti_smoothing_type not in {"SMA", "EMA", "WMA", "RMA"}:
            raise ValueError("lwti_smoothing_type must be SMA, EMA, WMA, or RMA")
        self.donchian_length = donchian_length
        self.lwti_period = lwti_period
        self.smooth_lwti = smooth_lwti
        self.lwti_smoothing_type = lwti_smoothing_type
        self.lwti_smoothing_period = lwti_smoothing_period
        self.volume_ma_period = volume_ma_period
        self.use_donchian = use_donchian
        self.use_lwti = use_lwti
        self.use_volume = use_volume
        self._highs: deque[float] = deque(maxlen=donchian_length)
        self._lows: deque[float] = deque(maxlen=donchian_length)
        self._closes: deque[float] = deque(maxlen=lwti_period)
        self._lwti_diffs: deque[float] = deque(maxlen=lwti_period)
        self._volumes: deque[float] = deque(maxlen=volume_ma_period)
        self._smooth_values: deque[float] = deque(maxlen=lwti_smoothing_period)
        self._atr = _WilderAverage(lwti_period)
        self._smooth_rma = _WilderAverage(lwti_smoothing_period)
        self._smooth_ema: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_basis: float | None = None
        self._basis_lag_2: float | None = None
        self.trade_counter = 0

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        in_position: bool,
    ) -> _SignalSnapshot | None:
        previous_close = self._previous_close
        previous_upper = self._previous_upper
        previous_lower = self._previous_lower
        previous_basis = self._previous_basis
        previous_counter = self.trade_counter

        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self._atr.update(true_range)

        lagged_close = self._closes[0] if len(self._closes) == self.lwti_period else None
        self._closes.append(close)
        if lagged_close is not None:
            self._lwti_diffs.append(close - lagged_close)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)

        if len(self._highs) < self.donchian_length:
            self._previous_close = close
            return None

        upper = max(self._highs)
        lower = min(self._lows)
        basis = (upper + lower) / 2.0
        lwti: float | None = None
        if len(self._lwti_diffs) == self.lwti_period and atr is not None and atr != 0.0:
            lwti = sum(self._lwti_diffs) / self.lwti_period / atr * 50.0 + 50.0
            if self.smooth_lwti:
                lwti = self._smooth(lwti)

        volume_ready = len(self._volumes) == self.volume_ma_period
        volume_sma = sum(self._volumes) / self.volume_ma_period if volume_ready else None
        volume_ok = not self.use_volume or (
            volume_sma is not None and volume > volume_sma
        )
        lwti_long = not self.use_lwti or (lwti is not None and lwti > 50.0)
        lwti_short = not self.use_lwti or (lwti is not None and lwti <= 50.0)
        crossed_up = (
            previous_close is not None
            and previous_upper is not None
            and previous_close <= previous_upper
            and close > previous_upper
        )
        crossed_down = (
            previous_close is not None
            and previous_lower is not None
            and previous_close >= previous_lower
            and close < previous_lower
        )
        basis_crossed = (
            previous_close is not None
            and previous_basis is not None
            and self._basis_lag_2 is not None
            and (
                (self._basis_lag_2 <= previous_close and previous_basis > close)
                or (self._basis_lag_2 >= previous_close and previous_basis < close)
            )
        )
        long_entry = (
            self.use_donchian
            and crossed_up
            and lwti_long
            and volume_ok
            and previous_counter == 0
        )
        short_entry = (
            self.use_donchian
            and crossed_down
            and lwti_short
            and volume_ok
            and previous_counter == 0
        )

        if in_position:
            self.trade_counter = 1
        elif basis_crossed:
            self.trade_counter = 0
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower
        self._basis_lag_2 = previous_basis
        self._previous_basis = basis
        return _SignalSnapshot(basis, long_entry, short_entry, basis_crossed)

    def _smooth(self, value: float) -> float | None:
        period = self.lwti_smoothing_period
        if self.lwti_smoothing_type == "EMA":
            if self._smooth_ema is None:
                self._smooth_values.append(value)
                if len(self._smooth_values) < period:
                    return None
                self._smooth_ema = sum(self._smooth_values) / period
            else:
                alpha = 2.0 / (period + 1.0)
                self._smooth_ema += alpha * (value - self._smooth_ema)
            return self._smooth_ema
        if self.lwti_smoothing_type == "RMA":
            return self._smooth_rma.update(value)
        self._smooth_values.append(value)
        if len(self._smooth_values) < period:
            return None
        if self.lwti_smoothing_type == "WMA":
            denominator = period * (period + 1) / 2.0
            return sum((index + 1) * item for index, item in enumerate(self._smooth_values)) / denominator
        return sum(self._smooth_values) / period

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._lwti_diffs.clear()
        self._volumes.clear()
        self._smooth_values.clear()
        self._atr.reset()
        self._smooth_rma.reset()
        self._smooth_ema = None
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._previous_basis = None
        self._basis_lag_2 = None
        self.trade_counter = 0


STRATEGY_SLUG = "donchian-lwti-volume-breakout"


class DonchianLwtiVolumeBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_donchian: bool = True
    donchian_length: PositiveInt = 96
    use_lwti: bool = True
    lwti_period: PositiveInt = 25
    smooth_lwti: bool = False
    lwti_smoothing_type: str = "SMA"
    lwti_smoothing_period: PositiveInt = 20
    use_volume: bool = True
    volume_ma_period: PositiveInt = 30
    use_stop_loss: bool = True
    use_take_profit: bool = True
    risk_reward: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class DonchianLwtiVolumeBreakout(Strategy):
    """Donchian breakout filtered by LWTI and volume.

    This ports FMZ 448079 on its source one-minute bars. A completed-bar close
    must cross the prior Donchian boundary. Entry is allowed once per channel
    half-cycle, and a basis cross rearms the strategy. Stops and profit targets
    use 1.02 times the distance from the actual fill to the signal-bar basis.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one position at a time and no reversal. The always-on
    basis-cross exit plus the optional basis-distance stop/target are the loss exit: any
    exit cancels open orders and closes reduce-only through a latch that holds (no
    entries) until the account is actually flat with nothing pending. A denied or rejected
    entry clears the pending-entry marker once flat so it cannot block later entries.
    After a restart the signal-bar basis behind the stop is unknown, so a net position
    without a captured fill and basis (or without a strategy record) is latch-closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch and
    denied-entry cleanup.
    """

    def __init__(self, config: DonchianLwtiVolumeBreakoutConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            donchian_length=int(config.donchian_length),
            lwti_period=int(config.lwti_period),
            smooth_lwti=config.smooth_lwti,
            lwti_smoothing_type=config.lwti_smoothing_type,
            lwti_smoothing_period=int(config.lwti_smoothing_period),
            volume_ma_period=int(config.volume_ma_period),
            use_donchian=config.use_donchian,
            use_lwti=config.use_lwti,
            use_volume=config.use_volume,
        )
        self._pending_side: OrderSide | None = None
        self._pending_basis: float | None = None
        self._entry_price: float | None = None
        self._entry_basis: float | None = None
        self._exit_pending = False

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
            self._update_signals(data, in_position=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        self._capture_fill(in_position)

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        snapshot = self._update_signals(bar, in_position=in_position)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position and (self._entry_price is None or self._entry_basis is None):
            # Restart lost the signal-bar basis (no preset stop distance) or the
            # strategy has no record of this position: close fail-safe.
            self._latch_exit(True)
            return
        if snapshot is None:
            return

        if in_position and self._should_exit(
            is_long=is_long,
            high=high,
            low=low,
            close=close,
            basis=snapshot.basis,
        ):
            self._latch_exit(True)
            return
        if in_position or self._pending_side is not None or self._has_pending_orders():
            return
        if snapshot.long_entry:
            self._submit_entry(OrderSide.BUY, close, snapshot.basis)
        elif snapshot.short_entry:
            self._submit_entry(OrderSide.SELL, close, snapshot.basis)

    def on_order_denied(self, event) -> None:
        self._clear_failed_entry(event)

    def on_order_rejected(self, event) -> None:
        self._clear_failed_entry(event)

    def _clear_failed_entry(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self.portfolio.is_flat(self.config.instrument_id):
            self._pending_side = None
            self._pending_basis = None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        self._pending_side = None
        self._pending_basis = None
        return False

    def _update_signals(self, bar: Bar, *, in_position: bool) -> _SignalSnapshot | None:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            in_position=in_position,
        )

    def _capture_fill(self, in_position: bool) -> None:
        if not in_position:
            if self._pending_side is None:
                self._entry_price = None
                self._entry_basis = None
            return
        if self._entry_price is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        self._entry_price = float(positions[0].avg_px_open)
        self._entry_basis = self._pending_basis
        self._pending_side = None
        self._pending_basis = None

    def _should_exit(
        self,
        *,
        is_long: bool,
        high: float,
        low: float,
        close: float,
        basis: float,
    ) -> bool:
        if self._entry_price is None or self._entry_basis is None:
            return (is_long and close < basis) or (not is_long and close > basis)
        distance = abs(self._entry_price - self._entry_basis) * 1.02
        if is_long:
            stop_hit = self.config.use_stop_loss and low <= self._entry_price - distance
            target_hit = self.config.use_take_profit and high >= self._entry_price + distance * self.config.risk_reward
            return stop_hit or target_hit or close < basis
        stop_hit = self.config.use_stop_loss and high >= self._entry_price + distance
        target_hit = self.config.use_take_profit and low <= self._entry_price - distance * self.config.risk_reward
        return stop_hit or target_hit or close > basis

    def _submit_entry(self, side: OrderSide, close: float, basis: float) -> None:
        quantity = self._quantity(close)
        if quantity is None:
            return
        self._pending_side = side
        self._pending_basis = basis
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signals.reset()
        self._pending_side = None
        self._pending_basis = None
        self._entry_price = None
        self._entry_basis = None

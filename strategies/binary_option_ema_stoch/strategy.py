from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Ema:
    """Incremental EMA initialized from the first observed source value."""

    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, source: float) -> float:
        if self.value is None:
            self.value = source
        else:
            self.value += self._alpha * (source - self.value)
        return self.value

    def reset(self) -> None:
        self.value = None


class _SignalState:
    """Calculates the FMZ EMA and Stochastic conditions one completed bar at a time."""

    def __init__(
        self,
        *,
        stoch_length: int,
        stoch_smooth_k: int,
        stoch_smooth_d: int,
        ema_high_length: int,
        ema_low_length: int,
        ema_close_length: int,
    ) -> None:
        self._high_ema = _Ema(ema_high_length)
        self._low_ema = _Ema(ema_low_length)
        self._close_ema = _Ema(ema_close_length)
        self._highs: deque[float] = deque(maxlen=stoch_length)
        self._lows: deque[float] = deque(maxlen=stoch_length)
        self._raw_k: deque[float] = deque(maxlen=stoch_smooth_k)
        self._smooth_k: deque[float] = deque(maxlen=stoch_smooth_d)
        self._stoch_length = stoch_length
        self._stoch_smooth_k = stoch_smooth_k
        self._stoch_smooth_d = stoch_smooth_d

    def update(self, *, open_: float, high: float, low: float, close: float) -> int:
        """Return 1 for long, -1 for short, and 0 when neither entry condition holds."""
        high_ema = self._high_ema.update(high)
        low_ema = self._low_ema.update(low)
        close_ema = self._close_ema.update(close)
        midpoint = (high_ema + low_ema) / 2.0

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._stoch_length:
            return 0
        highest = max(self._highs)
        lowest = min(self._lows)
        raw_k = 0.0 if highest <= lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_k.append(raw_k)
        if len(self._raw_k) < self._stoch_smooth_k:
            return 0
        k = sum(self._raw_k) / len(self._raw_k)
        self._smooth_k.append(k)
        if len(self._smooth_k) < self._stoch_smooth_d:
            return 0
        d = sum(self._smooth_k) / len(self._smooth_k)

        if close < low_ema and open_ < midpoint and close < close_ema and k < 50.0 and d < 50.0:
            return 1
        if close > high_ema and open_ > midpoint and close > close_ema and k > 50.0 and d > 50.0:
            return -1
        return 0

    def reset(self) -> None:
        self._high_ema.reset()
        self._low_ema.reset()
        self._close_ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._smooth_k.clear()


class BinaryOptionEmaStochConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 1
    stoch_smooth_d: PositiveInt = 3
    ema_high_length: PositiveInt = 4
    ema_low_length: PositiveInt = 4
    ema_close_length: PositiveInt = 21
    warmup_days: PositiveInt = 1
    max_total_exposure_fraction: PositiveFloat = 1.0


class BinaryOptionEmaStoch(Strategy):
    """EMA-band reversal strategy filtered by a price Stochastic oscillator.

    The completed three-minute bar is the only signal input. A long or short
    position remains open until the opposite signal requests a reversal; the
    FMZ source defines no independent stop-loss or take-profit exit.
    """

    def __init__(self, config: BinaryOptionEmaStochConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            stoch_length=int(config.stoch_length),
            stoch_smooth_k=int(config.stoch_smooth_k),
            stoch_smooth_d=int(config.stoch_smooth_d),
            ema_high_length=int(config.ema_high_length),
            ema_low_length=int(config.ema_low_length),
            ema_close_length=int(config.ema_close_length),
        )
        self._pending_side: int = 0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None or self._has_pending():
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        direction = self._signals.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not trade:
            return direction
        if self._pending_side:
            self._process_pending_side(bar.close.as_double())
            return direction
        if direction == 0:
            return direction
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return direction
        if is_long or is_short:
            self._close_for_reversal(direction)
            return direction
        self._enter(direction, bar.close.as_double())
        return direction

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="binary-option-ema-stoch",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="binary-option-ema-stoch",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _enter(self, direction: int, price: float) -> None:
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
                quantity=quantity,
            )
        )

    def _close_for_reversal(self, direction: int) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._pending_side = direction

    def _process_pending_side(self, price: float) -> bool:
        if not self._pending_side or not self.portfolio.is_flat(self.config.instrument_id):
            return False
        direction = self._pending_side
        self._pending_side = 0
        self._enter(direction, price)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_side = 0

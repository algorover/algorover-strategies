from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


class DemaRsiStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 21
    rsi_length: PositiveInt = 4
    rsi_smooth: PositiveInt = 4
    max_order_per_day: PositiveInt = 6
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.31
    max_hold_bars: PositiveInt = 168
    take_profit_ticks: PositiveInt = 100000
    stop_loss_ticks: PositiveInt = 100000
    trail_ticks: PositiveInt = 150
    use_session: bool = True
    session_start_minute: int = 240
    session_end_minute: int = 900
    warmup_days: PositiveInt = 3


class _Ema:
    """Minimal Pine-compatible EMA state seeded by the first available value."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _WilderRsi:
    """Pine-style RSI using Wilder averages seeded from initial changes."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.length:
                return None
            self.average_gain = sum(self.gains) / self.length
            self.average_loss = sum(self.losses) / self.length
        else:
            self.average_gain = ((self.average_gain * (self.length - 1)) + gain) / self.length
            self.average_loss = ((self.average_loss * (self.length - 1)) + loss) / self.length
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))

    def reset(self) -> None:
        self.previous = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = None
        self.average_loss = None


class DemaRsiStrategy(Strategy):
    """Bidirectional DEMA-RSI crossover strategy migrated from FMZ 440437.

    Signals use hourly closes. Risk thresholds retain Pine point semantics by
    converting configured points to instrument price ticks. The bar path follows
    the source emulator convention: the nearer of high and low is visited first.
    """

    def __init__(self, config: DemaRsiStrategyConfig) -> None:
        super().__init__(config)
        if not 0 <= config.session_start_minute < 1440:
            raise ValueError("session_start_minute must be between 0 and 1439")
        if not 1 <= config.session_end_minute <= 1440:
            raise ValueError("session_end_minute must be between 1 and 1440")
        if config.session_start_minute >= config.session_end_minute:
            raise ValueError("session_start_minute must be less than session_end_minute")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_first = _Ema(int(config.ma_length))
        self._ema_second = _Ema(int(config.ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._smooth = _Ema(int(config.rsi_smooth))
        self._previous_rsi: float | None = None
        self._previous_smooth: float | None = None
        self._held_bars = 0
        self._exit_pending = False
        self._direction = 0
        self._entry_price: float | None = None
        self._favorable_extreme: float | None = None
        self._trail_active = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._direction = 1
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._direction = -1
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        crossover, crossunder = self._update_indicators(close)
        in_session = self.session_contains(
            timestamp_ns=int(bar.ts_event),
            start_minute=int(self.config.session_start_minute),
            end_minute=int(self.config.session_end_minute),
            enabled=bool(self.config.use_session),
        )
        iid = self.config.instrument_id
        actual_direction = 1 if self.portfolio.is_net_long(iid) else -1 if self.portfolio.is_net_short(iid) else 0
        self._held_bars = self._held_bars + 1 if actual_direction else 0
        if actual_direction:
            self._direction = actual_direction
        risk_exit = bool(actual_direction and (self._entry_price is None or self._risk_exit(bar)))
        if self._exit_pending or (actual_direction and not in_session) or risk_exit or self._held_bars >= self.config.max_hold_bars:
            self._exit_pending = True
            self.cancel_all_orders(iid)
            if actual_direction:
                self.close_all_positions(iid, reduce_only=True)
            elif not self._has_pending():
                self._clear_position_state()
            return
        if self._has_pending():
            return
        if not actual_direction:
            self._clear_position_state()
        if not in_session:
            return

        target_direction = 1 if crossover else -1 if crossunder else 0
        if target_direction != 0 and target_direction != self._direction and not self._has_pending():
            if not self._submit_target_direction(target_direction, close):
                return
            self._direction = target_direction
            self._entry_price = close
            self._favorable_extreme = close
            self._trail_active = False

    @staticmethod
    def crossed(previous_fast: float | None, previous_slow: float | None, fast: float, slow: float) -> tuple[bool, bool]:
        """Return Pine-compatible crossover and crossunder results."""
        if previous_fast is None or previous_slow is None:
            return False, False
        return previous_fast <= previous_slow and fast > slow, previous_fast >= previous_slow and fast < slow

    @staticmethod
    def session_contains(*, timestamp_ns: int, start_minute: int, end_minute: int, enabled: bool) -> bool:
        """Return whether a UTC bar event is inside the source daily session."""
        if not enabled:
            return True
        timestamp = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc)
        minute = timestamp.hour * 60 + timestamp.minute
        return start_minute <= minute < end_minute

    @staticmethod
    def bar_path(open_price: float, high: float, low: float, close: float) -> tuple[float, float, float, float]:
        """Return the deterministic open-extreme-extreme-close emulator path."""
        if abs(open_price - high) < abs(open_price - low):
            return open_price, high, low, close
        return open_price, low, high, close

    def _update_indicators(self, close: float) -> tuple[bool, bool]:
        first = self._ema_first.update(close)
        dema = self._ema_second.update(first)
        rsi = self._rsi.update(dema)
        if rsi is None:
            return False, False
        smooth = self._smooth.update(rsi)
        result = self.crossed(self._previous_rsi, self._previous_smooth, rsi, smooth)
        self._previous_rsi = rsi
        self._previous_smooth = smooth
        return result

    def _risk_exit(self, bar: Bar) -> bool:
        assert self.instrument is not None
        assert self._entry_price is not None
        tick = self.instrument.price_increment.as_double()
        take_distance = int(self.config.take_profit_ticks) * tick
        stop_distance = int(self.config.stop_loss_ticks) * tick
        trail_distance = int(self.config.trail_ticks) * tick
        path = self.bar_path(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        for start, end in zip(path, path[1:]):
            if self._direction > 0:
                if start >= self._entry_price + take_distance or start <= self._entry_price - stop_distance:
                    return True
                if end > start:
                    if end >= self._entry_price + take_distance:
                        return True
                    self._favorable_extreme = max(self._favorable_extreme or self._entry_price, end)
                    self._trail_active = self._trail_active or self._favorable_extreme >= self._entry_price + trail_distance
                elif self._trail_active:
                    trail_stop = (self._favorable_extreme or self._entry_price) - trail_distance
                    if end <= max(self._entry_price - stop_distance, trail_stop):
                        return True
                elif end <= self._entry_price - stop_distance:
                    return True
            else:
                if start <= self._entry_price - take_distance or start >= self._entry_price + stop_distance:
                    return True
                if end < start:
                    if end <= self._entry_price - take_distance:
                        return True
                    self._favorable_extreme = min(self._favorable_extreme or self._entry_price, end)
                    self._trail_active = self._trail_active or self._favorable_extreme <= self._entry_price - trail_distance
                elif self._trail_active:
                    trail_stop = (self._favorable_extreme or self._entry_price) + trail_distance
                    if end >= min(self._entry_price + stop_distance, trail_stop):
                        return True
                elif end >= self._entry_price + stop_distance:
                    return True
        return False

    def _submit_target_direction(self, direction: int, price: float) -> bool:
        reversing = (direction > 0 and self.portfolio.is_net_short(self.config.instrument_id)) or (
            direction < 0 and self.portfolio.is_net_long(self.config.instrument_id)
        )
        closing_quantity = sum(float(p.quantity) for p in self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )) if reversing else 0.0
        quantity = self._qty(price, closing_quantity=closing_quantity)
        if quantity is None:
            return False
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
        ))
        return True

    def _qty(self, price: float, *, closing_quantity: float = 0.0):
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
            target_quantity = float(quantity)
            if closing_quantity:
                quantity = round_order_quantity(
                    raw_quantity=target_quantity + closing_quantity,
                    rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
                )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="dema-rsi", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-rsi", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": float(quantity) * price * float(self.instrument.multiplier),
                     "target_actual_notional": minimums.actual_notional,
                     "target_quantity": target_quantity, "closing_quantity": closing_quantity,
                     "submitted_notional": float(quantity) * price * float(self.instrument.multiplier)},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_position_state(self) -> None:
        self._held_bars = 0
        self._exit_pending = False
        self._direction = 0
        self._entry_price = None
        self._favorable_extreme = None
        self._trail_active = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_first.reset()
        self._ema_second.reset()
        self._rsi.reset()
        self._smooth.reset()
        self._previous_rsi = None
        self._previous_smooth = None
        self._clear_position_state()

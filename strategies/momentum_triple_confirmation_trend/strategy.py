from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-triple-confirmation-trend"


class _PineEma:
    """Calculate an EMA with Pine's SMA seed."""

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
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """Calculate RSI using Pine's RMA smoothing and initialization."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_value: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous_value is None:
            self.previous_value = value
            return None
        change = value - self.previous_value
        self.previous_value = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self.average_gain = sum(self._gains) / self.period
            self.average_loss = sum(self._losses) / self.period
        else:
            self.average_gain = (
                (self.period - 1) * self.average_gain + gain
            ) / self.period
            self.average_loss = (
                (self.period - 1) * self.average_loss + loss
            ) / self.period
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_value = None
        self._gains.clear()
        self._losses.clear()
        self.average_gain = None
        self.average_loss = None


class _PineAtr:
    """Calculate Pine ATR as a Wilder average of true range."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.clear()
        self.value = None


class _PineSupertrend:
    """Reproduce `ta.supertrend`, including Pine's direction convention."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr = _PineAtr(atr_period)
        self.factor = factor
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.value: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int]:
        previous_atr = self.atr.value
        atr = self.atr.update(high, low, close)
        if atr is None:
            self.previous_close = close
            return None, self.direction

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        previous_upper = self.upper_band if self.upper_band is not None else upper
        previous_lower = self.lower_band if self.lower_band is not None else lower
        previous_close = self.previous_close
        if not (
            lower > previous_lower
            or (previous_close is not None and previous_close < previous_lower)
        ):
            lower = previous_lower
        if not (
            upper < previous_upper
            or (previous_close is not None and previous_close > previous_upper)
        ):
            upper = previous_upper

        previous_value = self.value
        if previous_atr is None:
            direction = 1
        elif previous_value == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self.upper_band = upper
        self.lower_band = lower
        self.direction = direction
        self.value = lower if direction == -1 else upper
        self.previous_close = close
        return self.value, self.direction

    def reset(self) -> None:
        self.atr.reset()
        self.previous_close = None
        self.upper_band = None
        self.lower_band = None
        self.value = None
        self.direction = 1


class _SignalState:
    """Maintain all source indicators and return one closed-bar decision."""

    def __init__(
        self,
        momentum_length: int,
        momentum_rsi_limit: float,
        supertrend_atr_period: int,
        supertrend_factor: float,
        ema_period: int,
        ema_trail_percent: float,
    ) -> None:
        self.momentum_length = momentum_length
        self.momentum_rsi_limit = momentum_rsi_limit
        self.closes: deque[float] = deque(maxlen=momentum_length + 1)
        self.momentum_rsi = _PineRsi(momentum_length)
        self.supertrend = _PineSupertrend(supertrend_atr_period, supertrend_factor)
        self.ema = _PineEma(ema_period)
        self.ema_trail_fraction = ema_trail_percent / 100.0
        self.previous_ema: float | None = None
        self.ema_trail: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, float | None, int, float | None]:
        """Return long, short, SuperTrend value/direction, and momentum RSI."""
        self.closes.append(close)
        rsi_value: float | None = None
        if len(self.closes) == self.momentum_length + 1:
            momentum = close - self.closes[0]
            rsi_value = self.momentum_rsi.update(momentum)

        supertrend_value, direction = self.supertrend.update(high, low, close)
        ema_value = self.ema.update(close)
        if ema_value is not None:
            previous_trail = self.ema_trail if self.ema_trail is not None else 0.0
            distance = ema_value * self.ema_trail_fraction
            first_candidate = (
                ema_value - distance
                if ema_value > previous_trail
                else ema_value + distance
            )
            if (
                ema_value < previous_trail
                and self.previous_ema is not None
                and self.previous_ema < previous_trail
            ):
                second_candidate = min(previous_trail, ema_value + distance)
            else:
                second_candidate = first_candidate
            if (
                ema_value > previous_trail
                and self.previous_ema is not None
                and self.previous_ema > previous_trail
            ):
                self.ema_trail = max(previous_trail, ema_value - distance)
            else:
                self.ema_trail = second_candidate
            self.previous_ema = ema_value

        strong_momentum = (
            rsi_value is not None and rsi_value > self.momentum_rsi_limit
        )
        long_signal = (
            ema_value is not None
            and self.ema_trail is not None
            and ema_value > self.ema_trail
            and direction < 0
            and strong_momentum
        )
        short_signal = (
            ema_value is not None
            and self.ema_trail is not None
            and ema_value < self.ema_trail
            and direction > 0
            and strong_momentum
        )
        return long_signal, short_signal, supertrend_value, direction, rsi_value

    def reset(self) -> None:
        self.closes.clear()
        self.momentum_rsi.reset()
        self.supertrend.reset()
        self.ema.reset()
        self.previous_ema = None
        self.ema_trail = None


class MomentumTripleConfirmationTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 10
    momentum_rsi_limit: PositiveFloat = 60.0
    supertrend_atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    ema_period: PositiveInt = 12
    ema_trail_percent: PositiveFloat = 1.0
    trade_direction: str = "BOTH"
    use_dynamic_exit: bool = True
    use_static_exit: bool = False
    static_stop_loss_percent: PositiveFloat = 5.0
    static_take_profit_percent: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.71


class MomentumTripleConfirmationTrend(Strategy):
    """Trade triple-confirmed trends with source-compatible exit modes.

    One net position, entered only when flat with no open or in-flight order.
    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot; ``order_fraction`` 0.5 at leverage 1
    replaces the source fixed 50,000 USDT ``position_notional`` on a 100,000
    USDT account. At least one exit mode must be enabled: the dynamic SuperTrend
    exit (close through the trailing band) or the static percent stop from the
    actual average entry price (with its reduce-only take-profit limit). Every
    exit is a persistent latch: cancel open orders and keep closing reduce-only
    until flat with nothing pending; no entry meanwhile. After a restart the
    entry price is rebuilt from the position ``avg_px_open``; a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart entry-price rebuild.
    """

    def __init__(self, config: MomentumTripleConfirmationTrendConfig) -> None:
        super().__init__(config)
        if config.trade_direction not in {"LONG", "SHORT", "BOTH"}:
            raise ValueError("trade_direction must be LONG, SHORT, or BOTH")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not (config.use_dynamic_exit or config.use_static_exit):
            raise ValueError("enable use_dynamic_exit or use_static_exit (a loss exit is required)")
        if not 0.1 <= config.static_stop_loss_percent < 100:
            raise ValueError("static_stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            momentum_length=config.momentum_length,
            momentum_rsi_limit=config.momentum_rsi_limit,
            supertrend_atr_period=config.supertrend_atr_period,
            supertrend_factor=config.supertrend_factor,
            ema_period=config.ema_period,
            ema_trail_percent=config.ema_trail_percent,
        )
        self._entry_price: float | None = None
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal, supertrend, _, _ = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if self._has_pending():
            return

        if is_long or is_short:
            if not self._ensure_entry_price():
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if self._should_exit(bar, is_long, supertrend):
                self._latch_exit(True)
            return

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if long_signal and self.config.trade_direction in {"LONG", "BOTH"}:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_signal and self.config.trade_direction in {"SHORT", "BOTH"}:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update(
        self,
        bar: Bar,
    ) -> tuple[bool, bool, float | None, int, float | None]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _ensure_entry_price(self) -> bool:
        """Rebuild a missing entry price from the actual average entry; False without a record."""
        if self._entry_price is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending() or self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            return True
        self._exit_pending = False
        self._entry_price = None
        return False

    def _should_exit(self, bar: Bar, is_long: bool, supertrend: float | None) -> bool:
        if self.config.use_static_exit and self._entry_price is not None:
            pct = float(self.config.static_stop_loss_percent)
            # Scaled by 100 to avoid float boundary misses.
            if is_long:
                return bar.low.as_double() * 100.0 <= self._entry_price * (100.0 - pct)
            return bar.high.as_double() * 100.0 >= self._entry_price * (100.0 + pct)
        if not self.config.use_dynamic_exit or supertrend is None:
            return False
        close = bar.close.as_double()
        return close < supertrend if is_long else close > supertrend

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_position_opened(self, event: PositionOpened) -> None:
        """Record the fill and place the static take-profit when enabled."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        self._entry_price = float(event.avg_px_open)
        if not self.config.use_static_exit:
            return
        fraction = self.config.static_take_profit_percent / 100.0
        if event.entry == OrderSide.BUY:
            exit_side = OrderSide.SELL
            target = self._entry_price * (1.0 + fraction)
        else:
            exit_side = OrderSide.BUY
            target = self._entry_price * (1.0 - fraction)
        try:
            price = self.instrument.make_price(target)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.quantity,
                price=price,
                reduce_only=True,
            ),
        )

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
        if event.instrument_id == self.config.instrument_id:
            self._entry_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._entry_price = None
        self._exit_pending = False

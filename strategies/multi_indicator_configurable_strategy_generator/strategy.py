from __future__ import annotations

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-configurable-strategy-generator"


class MultiIndicatorConfigurableStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the EMA, RSI, stochastic, MACD, and ADX strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_enabled: bool = True
    only_one_ema: bool = False
    only_two_emas: bool = False
    ema_fast_length: PositiveInt = 50
    ema_middle_length: PositiveInt = 100
    ema_slow_length: PositiveInt = 200
    rsi_enabled: bool = True
    rsi_short_threshold: float = 52.0
    rsi_long_threshold: float = 48.0
    rsi_length: PositiveInt = 14
    stochastic_enabled: bool = True
    stochastic_k_length: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_smoothing: PositiveInt = 3
    stochastic_by_crossover: bool = True
    stochastic_short_threshold: float = 50.0
    stochastic_long_threshold: float = 50.0
    macd_enabled: bool = True
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    macd_oscillator_ma_type: str = "EMA"
    macd_signal_ma_type: str = "EMA"
    macd_add_positive_average: bool = False
    macd_subtract_negative_average: bool = False
    macd_positive_offset: float = 0.0
    macd_negative_offset: float = 0.0
    adx_enabled: bool = True
    adx_smoothing: PositiveInt = 14
    adx_di_length: PositiveInt = 14
    adx_threshold: float = 25.0
    long_stop_loss_pct: PositiveFloat = 0.4
    short_stop_loss_pct: PositiveFloat = 0.4
    long_take_profit_pct: PositiveFloat = 0.5
    short_take_profit_pct: PositiveFloat = 0.5
    max_consecutive_direction: PositiveInt = 3
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class _RollingSma:
    """Maintain a rolling arithmetic mean with a complete-window seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        if len(self.values) < self.period:
            return None
        return self.total / self.period

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _RollingEma:
    """Match Pine EMA seeding with the first complete simple mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _RollingSma(period)
        self.value: float | None = None
        self.alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self.seed.update(value)
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class _RollingRma:
    """Match Pine RMA seeding and Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _RollingSma(period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self.seed.update(value)
            return self.value
        self.value = (value + (self.period - 1.0) * self.value) / self.period
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class MultiIndicatorConfigurableStrategy(Strategy):
    """Trade only when every enabled source indicator confirms direction.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy fixed 1-unit
    order maps to ``order_fraction`` at the median benchmark-window close. Each fill
    gets reduce-only stop-market and limit protection from the actual average fill
    (``avg_px_open``). A position found without open protection (restart) gets it
    rebuilt from ``avg_px_open``; a position without a strategy position record, or
    whose protection cannot be priced, is closed reduce-only through a latched exit.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart protection
    rebuild and exit latch.
    """

    def __init__(self, config: MultiIndicatorConfigurableStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config(config)
        self.instrument: Instrument | None = None
        self.ema_fast = _RollingEma(config.ema_fast_length)
        self.ema_middle = _RollingEma(config.ema_middle_length)
        self.ema_slow = _RollingEma(config.ema_slow_length)
        self.rsi_up = _RollingRma(config.rsi_length)
        self.rsi_down = _RollingRma(config.rsi_length)
        self.macd_fast = self._make_average(config.macd_oscillator_ma_type, config.macd_fast_length)
        self.macd_slow = self._make_average(config.macd_oscillator_ma_type, config.macd_slow_length)
        self.macd_signal = self._make_average(config.macd_signal_ma_type, config.macd_signal_length)
        self.stochastic_k_sma = _RollingSma(config.stochastic_k_smoothing)
        self.stochastic_d_sma = _RollingSma(config.stochastic_d_smoothing)
        self.highs: deque[float] = deque(maxlen=config.stochastic_k_length)
        self.lows: deque[float] = deque(maxlen=config.stochastic_k_length)
        self.tr_rma = _RollingRma(config.adx_di_length)
        self.plus_dm_rma = _RollingRma(config.adx_di_length)
        self.minus_dm_rma = _RollingRma(config.adx_di_length)
        self.adx_rma = _RollingRma(config.adx_smoothing)
        self.previous_close: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.positive_histogram_total = 0.0
        self.positive_histogram_count = 0
        self.negative_histogram_total = 0.0
        self.negative_histogram_count = 0
        self.closed_directions: deque[int] = deque(maxlen=10)
        self.active_direction = 0
        self.protective_orders: list = []
        self._exit_pending = False

    @staticmethod
    def _validate_config(config: MultiIndicatorConfigurableStrategyConfig) -> None:
        if not config.ema_fast_length < config.ema_middle_length < config.ema_slow_length:
            raise ValueError("EMA lengths must be strictly increasing")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.macd_oscillator_ma_type not in {"EMA", "SMA"}:
            raise ValueError("MACD oscillator MA type must be EMA or SMA")
        if config.macd_signal_ma_type not in {"EMA", "SMA"}:
            raise ValueError("MACD signal MA type must be EMA or SMA")
        if not 1 <= config.max_consecutive_direction <= 10:
            raise ValueError("Maximum consecutive direction must be from 1 to 10")
        for name in ("long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.01 <= getattr(config, name) < 100.0:
                raise ValueError(f"{name} must be at least 0.01 and below 100")
        if config.short_take_profit_pct >= 100.0:
            raise ValueError("short_take_profit_pct must be below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

    @staticmethod
    def _make_average(kind: str, period: int) -> _RollingSma | _RollingEma:
        """Return the configured stateful moving average."""
        return _RollingEma(period) if kind == "EMA" else _RollingSma(period)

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_indicators(bar)
        direction = self._current_direction()
        instrument_id = self.config.instrument_id
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if self._exit_pending:
            if self._latch_exit(direction != 0):
                return
            direction = 0
        elif direction != 0 and not inflight and not self.cache.orders_open(
            instrument_id=instrument_id, strategy_id=self.id,
        ):
            # Restart or lost protection: rebuild it from the actual average fill, or exit.
            if not self._protect():
                self._latch_exit(True)
            return
        if signal == 0 or direction != 0:
            return
        if not self._direction_is_allowed(signal):
            return
        if inflight:
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        self._submit_market_order(side, bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> int:
        """Update every indicator and return -1, 0, or 1 for the source signal."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ema_fast = self.ema_fast.update(close)
        ema_middle = self.ema_middle.update(close)
        ema_slow = self.ema_slow.update(close)

        rsi = self._update_rsi(close)
        stochastic_k, stochastic_d = self._update_stochastic(close, high, low)
        histogram, positive_average, negative_average = self._update_macd(close)
        adx = self._update_adx(close, high, low)

        return self._signal_direction(
            config=self.config,
            close=close,
            ema_fast=ema_fast,
            ema_middle=ema_middle,
            ema_slow=ema_slow,
            rsi=rsi,
            stochastic_k=stochastic_k,
            stochastic_d=stochastic_d,
            histogram=histogram,
            positive_histogram_average=positive_average,
            negative_histogram_average=negative_average,
            adx=adx,
        )

    def _update_rsi(self, close: float) -> float | None:
        if self.previous_close is None:
            return None
        change = close - self.previous_close
        average_up = self.rsi_up.update(max(change, 0.0))
        average_down = self.rsi_down.update(max(-change, 0.0))
        if average_up is None or average_down is None:
            return None
        if average_down == 0.0:
            return 100.0
        if average_up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_up / average_down)

    def _update_stochastic(self, close: float, high: float, low: float) -> tuple[float | None, float | None]:
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.config.stochastic_k_length:
            return None, None
        highest = max(self.highs)
        lowest = min(self.lows)
        raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        k = self.stochastic_k_sma.update(raw_k)
        d = None if k is None else self.stochastic_d_sma.update(k)
        return k, d

    def _update_macd(self, close: float) -> tuple[float | None, float, float]:
        fast = self.macd_fast.update(close)
        slow = self.macd_slow.update(close)
        if fast is None or slow is None:
            return None, 0.0, 0.0
        macd = fast - slow
        signal = self.macd_signal.update(macd)
        if signal is None:
            return None, 0.0, 0.0
        histogram = macd - signal
        if histogram > 0.0:
            self.positive_histogram_total += histogram
            self.positive_histogram_count += 1
        elif histogram < 0.0:
            self.negative_histogram_total += histogram
            self.negative_histogram_count += 1
        positive_average = (
            self.positive_histogram_total / self.positive_histogram_count
            if self.positive_histogram_count
            else 0.0
        )
        negative_average = (
            self.negative_histogram_total / self.negative_histogram_count
            if self.negative_histogram_count
            else 0.0
        )
        return histogram, positive_average, negative_average

    def _update_adx(self, close: float, high: float, low: float) -> float | None:
        if self.previous_close is None or self.previous_high is None or self.previous_low is None:
            self.previous_close = close
            self.previous_high = high
            self.previous_low = low
            return None
        upward = high - self.previous_high
        downward = self.previous_low - low
        plus_dm = upward if upward > downward and upward > 0.0 else 0.0
        minus_dm = downward if downward > upward and downward > 0.0 else 0.0
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        smoothed_tr = self.tr_rma.update(true_range)
        smoothed_plus = self.plus_dm_rma.update(plus_dm)
        smoothed_minus = self.minus_dm_rma.update(minus_dm)
        self.previous_close = close
        self.previous_high = high
        self.previous_low = low
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None or smoothed_tr == 0.0:
            return None
        plus_di = 100.0 * smoothed_plus / smoothed_tr
        minus_di = 100.0 * smoothed_minus / smoothed_tr
        denominator = plus_di + minus_di
        dx = 100.0 * abs(plus_di - minus_di) / (denominator if denominator != 0.0 else 1.0)
        return self.adx_rma.update(dx)

    @staticmethod
    def _signal_direction(
        *,
        config: MultiIndicatorConfigurableStrategyConfig,
        close: float,
        ema_fast: float | None,
        ema_middle: float | None,
        ema_slow: float | None,
        rsi: float | None,
        stochastic_k: float | None,
        stochastic_d: float | None,
        histogram: float | None,
        positive_histogram_average: float,
        negative_histogram_average: float,
        adx: float | None,
    ) -> int:
        """Apply the enabled source filters and return their shared direction."""
        required = (ema_fast, ema_middle, ema_slow, rsi, stochastic_k, stochastic_d, histogram, adx)
        enabled = (config.ema_enabled, config.rsi_enabled, config.stochastic_enabled, config.macd_enabled, config.adx_enabled)
        if any(enabled) and all(value is None for value in required):
            return 0

        if config.only_one_ema:
            ema_long = ema_fast is not None and close > ema_fast
            ema_short = ema_fast is not None and close < ema_fast
        elif config.only_two_emas:
            ema_long = ema_fast is not None and ema_middle is not None and ema_fast > ema_middle
            ema_short = ema_fast is not None and ema_middle is not None and ema_fast < ema_middle
        else:
            ema_long = ema_fast is not None and ema_middle is not None and ema_slow is not None and ema_fast > ema_middle > ema_slow
            ema_short = ema_fast is not None and ema_middle is not None and ema_slow is not None and ema_fast < ema_middle < ema_slow
        long_filters = [not config.ema_enabled or ema_long]
        short_filters = [not config.ema_enabled or ema_short]
        long_filters.append(not config.rsi_enabled or (rsi is not None and rsi < config.rsi_long_threshold))
        short_filters.append(not config.rsi_enabled or (rsi is not None and rsi > config.rsi_short_threshold))
        if config.stochastic_by_crossover:
            stochastic_long = stochastic_k is not None and stochastic_d is not None and stochastic_k > stochastic_d
            stochastic_short = stochastic_k is not None and stochastic_d is not None and stochastic_k < stochastic_d
        else:
            stochastic_long = stochastic_k is not None and stochastic_k < config.stochastic_long_threshold
            stochastic_short = stochastic_k is not None and stochastic_k > config.stochastic_short_threshold
        long_filters.append(not config.stochastic_enabled or stochastic_long)
        short_filters.append(not config.stochastic_enabled or stochastic_short)
        long_histogram_limit = (
            negative_histogram_average - config.macd_negative_offset
            if config.macd_subtract_negative_average
            else config.macd_negative_offset
        )
        short_histogram_limit = (
            positive_histogram_average + config.macd_positive_offset
            if config.macd_add_positive_average
            else config.macd_positive_offset
        )
        long_filters.append(not config.macd_enabled or (histogram is not None and histogram < long_histogram_limit))
        short_filters.append(not config.macd_enabled or (histogram is not None and histogram > short_histogram_limit))
        long_filters.append(not config.adx_enabled or (adx is not None and adx > config.adx_threshold))
        short_filters.append(not config.adx_enabled or (adx is not None and adx > config.adx_threshold))
        if all(long_filters):
            return 1
        if all(short_filters):
            return -1
        return 0

    def _direction_is_allowed(self, direction: int) -> bool:
        """Limit consecutive closed trades in one direction as configured."""
        return self._direction_is_allowed_for_history(
            direction,
            list(self.closed_directions),
            self.config.max_consecutive_direction,
        )

    @staticmethod
    def _direction_is_allowed_for_history(direction: int, history: list[int], maximum: int) -> bool:
        """Return whether recent closed positions permit the requested direction."""
        recent = history[-maximum:]
        return len(recent) < maximum or any(item != direction for item in recent)

    def _current_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_order(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_opened(self, event) -> None:
        """Attach stop-loss and take-profit orders to the filled entry price."""
        if self.instrument is None:
            return
        if not self._protect():
            self._latch_exit(True)

    def _protect(self) -> bool:
        """Submit reduce-only protection from the actual average fill; False when impossible."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        position = positions[0]
        self.active_direction = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        if self.active_direction > 0:
            exit_side = OrderSide.SELL
            stop_raw = position.avg_px_open * (1.0 - self.config.long_stop_loss_pct / 100.0)
            take_raw = position.avg_px_open * (1.0 + self.config.long_take_profit_pct / 100.0)
        else:
            exit_side = OrderSide.BUY
            stop_raw = position.avg_px_open * (1.0 + self.config.short_stop_loss_pct / 100.0)
            take_raw = position.avg_px_open * (1.0 - self.config.short_take_profit_pct / 100.0)
        try:
            stop_price = self.instrument.make_price(stop_raw)
            take_price = self.instrument.make_price(take_raw)
        except ValueError:
            self.log.warning("Protective price is invalid for the instrument")
            return False
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        take_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            price=take_price,
            reduce_only=True,
        )
        self.protective_orders = [stop_order, take_order]
        self.submit_order(stop_order)
        self.submit_order(take_order)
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
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        if self.active_direction != 0:
            self.closed_directions.append(self.active_direction)
        self.active_direction = 0
        for order in self.protective_orders:
            if not order.is_closed:
                self.cancel_order(order)
        self.protective_orders.clear()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for indicator in (
            self.ema_fast,
            self.ema_middle,
            self.ema_slow,
            self.rsi_up,
            self.rsi_down,
            self.macd_fast,
            self.macd_slow,
            self.macd_signal,
            self.stochastic_k_sma,
            self.stochastic_d_sma,
            self.tr_rma,
            self.plus_dm_rma,
            self.minus_dm_rma,
            self.adx_rma,
        ):
            indicator.reset()
        self.highs.clear()
        self.lows.clear()
        self.previous_close = None
        self.previous_high = None
        self.previous_low = None
        self.positive_histogram_total = 0.0
        self.positive_histogram_count = 0
        self.negative_histogram_total = 0.0
        self.negative_histogram_count = 0
        self.closed_directions.clear()
        self.active_direction = 0
        self.protective_orders.clear()
        self._exit_pending = False

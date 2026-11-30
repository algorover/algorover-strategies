from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "speculation-gulf-sar"


class _ParabolicSar:
    """Parabolic SAR using Pine's start, increment, and maximum inputs."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start

        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


def _mean(values: deque[float]) -> float:
    return sum(values) / len(values)


def _standard_deviation(values: deque[float]) -> float:
    average = _mean(values)
    return sqrt(sum((value - average) ** 2 for value in values) / len(values))


def _linear_regression(values: deque[float]) -> float:
    """Return Pine linreg at offset zero for a complete rolling window."""

    count = len(values)
    x_average = (count - 1) / 2.0
    y_average = _mean(values)
    denominator = sum((index - x_average) ** 2 for index in range(count))
    slope = sum(
        (index - x_average) * (value - y_average)
        for index, value in enumerate(values)
    ) / denominator
    return y_average + slope * (count - 1 - x_average)


class _SignalState:
    """Maintain the Pine indicator state and produce long-only entry decisions."""

    def __init__(self, config: SpeculationGulfSarConfig) -> None:
        self.config = config
        self.sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        history_size = max(
            int(config.ma_length),
            int(config.volatility_length),
            int(config.bb_length),
            int(config.keltner_length) * 2,
        )
        self.opens: deque[float] = deque(maxlen=history_size)
        self.highs: deque[float] = deque(maxlen=history_size)
        self.lows: deque[float] = deque(maxlen=history_size)
        self.closes: deque[float] = deque(maxlen=history_size)
        self.ranges: deque[float] = deque(maxlen=int(config.keltner_length))
        self.spikes: deque[float] = deque(maxlen=int(config.volatility_length))
        self.momentum_inputs: deque[float] = deque(maxlen=int(config.keltner_length))
        self.previous_close: float | None = None
        self.previous_sar: float | None = None
        self.ema: float | None = None
        self.ema_count = 0
        self.previous_momentum: float | None = None
        self.bars_since_flip: int | None = None
        self.breakout_point: float | None = None
        self.risk_stop_low: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> bool:
        prior_close = self.previous_close
        prior_sar = self.previous_sar
        true_range = high - low
        if prior_close is not None:
            true_range = max(high - low, abs(high - prior_close), abs(low - prior_close))

        self.opens.append(open_)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.spikes.append(close - open_)
        self.ranges.append(true_range if self.config.use_true_range else high - low)
        sar = self.sar.update(high, low, close)
        self._update_average(close)

        flip = (
            sar is not None
            and prior_sar is not None
            and prior_close is not None
            and prior_close < prior_sar
            and close > sar
        )
        if flip:
            self.bars_since_flip = 0
            self.breakout_point = prior_sar
            self.risk_stop_low = min(list(self.lows)[-5:])
        elif self.bars_since_flip is not None:
            self.bars_since_flip += 1

        momentum = self._momentum()
        filters_ready = self._filters_ready(momentum)
        within_window = (
            self.bars_since_flip is not None
            and self.bars_since_flip < int(self.config.entry_window_bars)
        )
        if self.config.sar_signal == "flip":
            sar_entry = sar is not None and close > sar and within_window
        else:
            sar_entry = (
                within_window
                and self.breakout_point is not None
                and open_ < self.breakout_point
                and close > self.breakout_point
            )

        self.previous_close = close
        self.previous_sar = sar
        if momentum is not None:
            self.previous_momentum = momentum
        return bool(sar_entry and filters_ready)

    def _update_average(self, close: float) -> None:
        if self.ema is None:
            self.ema = close
        elif self.config.ma_type == "ema":
            alpha = 2.0 / (int(self.config.ma_length) + 1.0)
            self.ema = alpha * close + (1.0 - alpha) * self.ema
        else:
            self.ema = _mean(deque(list(self.closes)[-int(self.config.ma_length) :]))
        self.ema_count += 1

    def _momentum(self) -> float | None:
        length = int(self.config.keltner_length)
        if len(self.highs) < length or len(self.closes) < length:
            return None
        recent_highs = list(self.highs)[-length:]
        recent_lows = list(self.lows)[-length:]
        recent_closes = list(self.closes)[-length:]
        midpoint = (max(recent_highs) + min(recent_lows)) / 2.0
        baseline = (midpoint + sum(recent_closes) / length) / 2.0
        self.momentum_inputs.append(self.closes[-1] - baseline)
        if len(self.momentum_inputs) < length:
            return None
        return _linear_regression(self.momentum_inputs)

    def _filters_ready(self, momentum: float | None) -> bool:
        close = self.closes[-1]
        ma_ok = not self.config.use_ma_filter or (
            self.ema_count >= int(self.config.ma_length)
            and self.ema is not None
            and close > self.ema
        )
        volatility_ok = not self.config.use_volatility_filter or (
            len(self.spikes) >= int(self.config.volatility_length)
            and self.spikes[-1] > _standard_deviation(self.spikes)
        )
        squeeze_ok = not self.config.use_squeeze_filter or (
            momentum is not None
            and self.previous_momentum is not None
            and momentum > self.previous_momentum
        )
        return ma_ok and volatility_ok and squeeze_ok

    def reset(self) -> None:
        self.__init__(self.config)


def _exit_signal(
    mode: str,
    close: float,
    sar: float | None,
    high: float,
    low: float,
    stop_price: float | None,
    target_price: float | None,
) -> bool:
    """Evaluate the source exit modes, giving a touched stop priority."""

    if mode == "sar_flip":
        return sar is not None and close < sar
    if stop_price is not None and low <= stop_price:
        return True
    return target_price is not None and high >= target_price


class SpeculationGulfSarConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    sar_signal: str = "flip"
    entry_window_bars: PositiveInt = 4
    use_ma_filter: bool = True
    ma_type: str = "ema"
    ma_length: PositiveInt = 100
    use_volatility_filter: bool = True
    volatility_length: PositiveInt = 100
    use_squeeze_filter: bool = True
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    keltner_length: PositiveInt = 20
    keltner_multiplier: PositiveFloat = 1.5
    use_true_range: bool = True
    take_profit_mode: str = "sar_flip"
    fixed_take_profit_pct: PositiveFloat = 1.5
    fixed_stop_loss_pct: PositiveFloat = 1.0
    risk_reward_ratio: PositiveFloat = 1.0
    enable_trailing: bool = False
    trailing_deviation_pct: PositiveFloat = 0.1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class SpeculationGulfSar(Strategy):
    """Trade the FMZ long-only SAR trend signal with its three exit modes.

    Managed runtime (Strategy Refactor V3): the legacy fixed ``trade_size`` of one unit
    is replaced by ``order_fraction`` of ``initial_capital x leverage`` through the shared
    capital-fraction decision with the Runtime exposure snapshot. Source exits close
    reduce-only. The added ``stop_loss_pct`` loss exit (the default SAR-flip mode has no
    stop) closes reduce-only when a completed bar low breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending; a restart
    without local exit levels is covered by the same check.
    """

    def __init__(self, config: SpeculationGulfSarConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.fixed_stop_loss_pct < 100.0:
            raise ValueError("fixed_stop_loss_pct must be at least 0.1 and below 100")
        if config.sar_start > config.sar_maximum:
            raise ValueError("sar_start must not exceed sar_maximum")
        if config.sar_signal not in {"flip", "breakout"}:
            raise ValueError("sar_signal must be flip or breakout")
        if config.ma_type not in {"ema", "sma"}:
            raise ValueError("ma_type must be ema or sma")
        if config.take_profit_mode not in {"sar_flip", "fixed", "risk_reward"}:
            raise ValueError("take_profit_mode must be sar_flip, fixed, or risk_reward")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(config)
        self._entry_price: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._trailing_active = False
        self._trailing_high: float | None = None
        self._recent_lows: deque[float] = deque(maxlen=5)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, trade=True)

    def _advance(self, bar: Bar, trade: bool) -> None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        entry = self._signals.update(open_, high, low, close)
        sar = self._signals.previous_sar
        self._recent_lows.append(low)

        if not trade:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(low)
        if self._exit_pending or stop_hit:
            self._clear_position_state()
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            if self._trailing_exit(high, low) or _exit_signal(
                self.config.take_profit_mode,
                close,
                sar,
                high,
                low,
                self._stop_price,
                None if self.config.enable_trailing else self._target_price,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_position_state()
            return
        if entry and not self._has_open_or_pending_position():
            quantity = self._qty(close)
            if quantity is None:
                return
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
            self.submit_order(order)
            self._set_position_levels(close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        """Long percent loss exit from the actual average fill; restart-safe."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _set_position_levels(self, entry_price: float) -> None:
        self._entry_price = entry_price
        if self.config.take_profit_mode == "fixed":
            self._stop_price = entry_price * (1.0 - float(self.config.fixed_stop_loss_pct) / 100.0)
            self._target_price = entry_price * (1.0 + float(self.config.fixed_take_profit_pct) / 100.0)
        elif self.config.take_profit_mode == "risk_reward":
            tick = self.instrument.price_increment.as_double() if self.instrument is not None else 0.0
            stop_low = self._signals.risk_stop_low
            self._stop_price = (stop_low if stop_low is not None else min(self._recent_lows)) - 10.0 * tick
            risk = entry_price - self._stop_price
            self._target_price = entry_price + float(self.config.risk_reward_ratio) * risk
        else:
            self._stop_price = None
            self._target_price = entry_price * (1.0 + float(self.config.fixed_take_profit_pct) / 100.0)

    def _trailing_exit(self, high: float, low: float) -> bool:
        if not self.config.enable_trailing or self._target_price is None:
            return False
        if high >= self._target_price:
            self._trailing_active = True
        if not self._trailing_active:
            return False
        self._trailing_high = high if self._trailing_high is None else max(self._trailing_high, high)
        trailing_stop = self._trailing_high * (
            1.0 - float(self.config.trailing_deviation_pct) / 100.0
        )
        return low <= trailing_stop

    def _has_open_or_pending_position(self) -> bool:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return True
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return bool(orders)

    def _clear_position_state(self) -> None:
        self._entry_price = None
        self._stop_price = None
        self._target_price = None
        self._trailing_active = False
        self._trailing_high = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._recent_lows.clear()
        self._clear_position_state()
        self._exit_pending = False

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class _SignalValues:
    """Return structure for one completed source bar."""

    awesome: float | None
    previous_awesome: float | None
    stochastic_k: float | None
    stochastic_d: float | None
    rsi: float | None
    atr: float | None


class _SignalState:
    """Calculate the Pine indicators with their original smoothing rules."""

    def __init__(
        self,
        fast_length: int,
        slow_length: int,
        stochastic_length: int,
        stochastic_k_smoothing: int,
        stochastic_d_smoothing: int,
        rsi_length: int,
        atr_length: int,
    ) -> None:
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.stochastic_length = stochastic_length
        self.stochastic_k_smoothing = stochastic_k_smoothing
        self.stochastic_d_smoothing = stochastic_d_smoothing
        self.rsi_length = rsi_length
        self.atr_length = atr_length
        self._hl2: deque[float] = deque(maxlen=slow_length)
        self._highs: deque[float] = deque(maxlen=stochastic_length)
        self._lows: deque[float] = deque(maxlen=stochastic_length)
        self._raw_stochastic: deque[float] = deque(maxlen=stochastic_k_smoothing)
        self._smoothed_stochastic: deque[float] = deque(maxlen=stochastic_d_smoothing)
        self._previous_close: float | None = None
        self._previous_rsi_source: float | None = None
        self._previous_awesome: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._tr_seed: list[float] = []
        self._atr: float | None = None

    def update(self, high: float, low: float, close: float) -> _SignalValues:
        """Update one bar and return values aligned to that completed bar."""
        previous_close = self._previous_close
        self._hl2.append((high + low) / 2.0)
        self._highs.append(high)
        self._lows.append(low)

        awesome = self._awesome()
        stochastic_k, stochastic_d = self._stochastic(close)
        rsi = self._update_rsi(close, self._previous_rsi_source)
        atr = self._update_atr(high, low, previous_close)
        values = _SignalValues(
            awesome=awesome,
            previous_awesome=self._previous_awesome,
            stochastic_k=stochastic_k,
            stochastic_d=stochastic_d,
            rsi=rsi,
            atr=atr,
        )
        if awesome is not None:
            self._previous_awesome = awesome
        self._previous_close = close
        self._previous_rsi_source = close
        return values

    def _awesome(self) -> float | None:
        if len(self._hl2) < self.slow_length:
            return None
        values = list(self._hl2)
        fast = sum(values[-self.fast_length :]) / self.fast_length
        slow = sum(values) / self.slow_length
        return (fast - slow) * 1000.0

    def _stochastic(self, close: float) -> tuple[float | None, float | None]:
        if len(self._highs) < self.stochastic_length:
            return None, None
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 0.0 if highest <= lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_stochastic.append(raw)
        if len(self._raw_stochastic) < self.stochastic_k_smoothing:
            return None, None
        k = sum(self._raw_stochastic) / self.stochastic_k_smoothing
        self._smoothed_stochastic.append(k)
        if len(self._smoothed_stochastic) < self.stochastic_d_smoothing:
            return k, None
        d = sum(self._smoothed_stochastic) / self.stochastic_d_smoothing
        return k, d

    def _update_rsi(self, close: float, previous_close: float | None) -> float | None:
        if previous_close is None:
            return None
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._rsi_seed_gains) / self.rsi_length
            self._average_loss = sum(self._rsi_seed_losses) / self.rsi_length
        else:
            weight = self.rsi_length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_length
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_length
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 0.0
        ratio = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + ratio)

    def _update_atr(
        self,
        high: float,
        low: float,
        previous_close: float | None,
    ) -> float | None:
        true_range = high - low
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        if self._atr is None:
            self._tr_seed.append(true_range)
            if len(self._tr_seed) < self.atr_length:
                return None
            self._atr = sum(self._tr_seed) / self.atr_length
        else:
            self._atr = (
                self._atr * (self.atr_length - 1) + true_range
            ) / self.atr_length
        return self._atr

    def reset(self) -> None:
        self.__init__(
            self.fast_length,
            self.slow_length,
            self.stochastic_length,
            self.stochastic_k_smoothing,
            self.stochastic_d_smoothing,
            self.rsi_length,
            self.atr_length,
        )


class AoStochRsiAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the AO, stochastic, RSI, and ATR strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 34
    stochastic_length: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_smoothing: PositiveInt = 3
    rsi_length: PositiveInt = 10
    atr_length: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 6


class AoStochRsiAtr(Strategy):
    """Port of the FMZ AO, stochastic, RSI, and ATR strategy."""

    def __init__(self, config: AoStochRsiAtrConfig) -> None:
        super().__init__(config)
        if config.fast_length > config.slow_length:
            raise ValueError("fast_length must not exceed slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            config.fast_length,
            config.slow_length,
            config.stochastic_length,
            config.stochastic_k_smoothing,
            config.stochastic_d_smoothing,
            config.rsi_length,
            config.atr_length,
        )
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._exit_touched(bar):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_levels()
            self._update(bar)
            return

        values = self._update(bar)
        side = self._signal_side(values)
        if side is None or self._has_pending():
            return
        self._apply_signal(side, bar, values.atr)

    def _update(self, bar: Bar) -> _SignalValues:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    @staticmethod
    def _signal_side(values: _SignalValues) -> OrderSide | None:
        required = (
            values.awesome,
            values.previous_awesome,
            values.stochastic_k,
            values.rsi,
            values.atr,
        )
        if any(value is None for value in required):
            return None
        if (
            values.stochastic_k < 20.0
            and values.rsi < 30.0
            and values.awesome > values.previous_awesome
        ):
            return OrderSide.BUY
        if (
            values.stochastic_k > 80.0
            and values.rsi > 70.0
            and values.awesome < values.previous_awesome
        ):
            return OrderSide.SELL
        return None

    def _apply_signal(self, side: OrderSide, bar: Bar, atr: float | None) -> None:
        assert self.instrument is not None
        assert atr is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_same_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if not already_same_side:
            try:
                price = bar.close.as_double()
                equity, gross, reserved = sizing_snapshot(self, price)
                decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if is_long or is_short else 1.0)
                quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
                minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
            except OrderSizingError as exc:
                emit_order_sizing_rejection(strategy_slug="ao-stoch-rsi-atr", error=exc, instrument_id=str(self.config.instrument_id))
                return
            emit_order_sizing_approved(strategy_slug="ao-stoch-rsi-atr", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                )
            )
        self._stop_price, self._take_profit_price = self._exit_levels(
            side,
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            atr,
        )

    @staticmethod
    def _exit_levels(
        side: OrderSide,
        high: float,
        low: float,
        close: float,
        atr: float,
    ) -> tuple[float, float]:
        """Return the source stop and take-profit prices for an entry signal."""
        if side == OrderSide.BUY:
            return low - atr, close + atr
        return high + atr, close - atr

    def _exit_touched(self, bar: Bar) -> bool:
        if self._stop_price is None or self._take_profit_price is None:
            return False
        if self.portfolio.is_net_long(self.config.instrument_id):
            return (
                bar.low.as_double() <= self._stop_price
                or bar.high.as_double() >= self._take_profit_price
            )
        if self.portfolio.is_net_short(self.config.instrument_id):
            return (
                bar.high.as_double() >= self._stop_price
                or bar.low.as_double() <= self._take_profit_price
            )
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_exit_levels(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._clear_exit_levels()

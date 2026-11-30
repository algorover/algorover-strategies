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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _ChannelSignal:
    """Return structure for one SSL channel update."""

    state: int | None
    previous_state: int | None


@dataclass(frozen=True)
class _SignalValues:
    """Return structure for the two channels and Stochastic RSI values."""

    channel1: _ChannelSignal
    channel2: _ChannelSignal
    stochastic_k: float | None
    stochastic_d: float | None


class _SmaWindow:
    """Maintain a fixed-size simple moving average window."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.length:
            return None
        return sum(self._values) / self.length


class _SslChannelState:
    """Track the persistent Pine SSL state for one high and low SMA pair."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._high_sma = _SmaWindow(length)
        self._low_sma = _SmaWindow(length)
        self._state: int | None = None

    def update(self, high: float, low: float, close: float, use_wicks: bool) -> _ChannelSignal:
        high_average = self._high_sma.update(high)
        low_average = self._low_sma.update(low)
        previous_state = self._state
        if high_average is not None and low_average is not None:
            if (high if use_wicks else close) > high_average:
                self._state = 1
            elif (low if use_wicks else close) < low_average:
                self._state = -1
        return _ChannelSignal(self._state, previous_state)


class _StochRsiState:
    """Calculate Pine RSI, stochastic normalization, and SMA smoothing."""

    def __init__(
        self,
        rsi_length: int,
        stochastic_length: int,
        k_smoothing: int,
        d_smoothing: int,
    ) -> None:
        self.rsi_length = rsi_length
        self.stochastic_length = stochastic_length
        self.k_smoothing = k_smoothing
        self.d_smoothing = d_smoothing
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi_values: deque[float] = deque(maxlen=stochastic_length)
        self._raw_values: deque[float] = deque(maxlen=k_smoothing)
        self._k_values: deque[float] = deque(maxlen=d_smoothing)

    def update(self, close: float) -> tuple[float | None, float | None]:
        rsi = self._update_rsi(close)
        if rsi is None:
            return None, None
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.stochastic_length:
            return None, None
        highest = max(self._rsi_values)
        lowest = min(self._rsi_values)
        raw = 0.0 if highest <= lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        self._raw_values.append(raw)
        if len(self._raw_values) < self.k_smoothing:
            return None, None
        k = sum(self._raw_values) / self.k_smoothing
        self._k_values.append(k)
        if len(self._k_values) < self.d_smoothing:
            return k, None
        return k, sum(self._k_values) / self.d_smoothing

    def _update_rsi(self, close: float) -> float | None:
        previous_close = self._previous_close
        self._previous_close = close
        if previous_close is None:
            return None
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_length
            self._average_loss = sum(self._seed_losses) / self.rsi_length
        else:
            weight = self.rsi_length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_length
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_length
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 0.0
        ratio = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + ratio)


class _SignalState:
    """Update both SSL channels before evaluating the original entry expression."""

    def __init__(
        self,
        channel1_length: int,
        channel2_length: int,
        rsi_length: int,
        stochastic_length: int,
        k_smoothing: int,
        d_smoothing: int,
        use_wicks: bool,
    ) -> None:
        self.channel1_length = channel1_length
        self.channel2_length = channel2_length
        self.rsi_length = rsi_length
        self.stochastic_length = stochastic_length
        self.k_smoothing = k_smoothing
        self.d_smoothing = d_smoothing
        self.use_wicks = use_wicks
        self._channel1 = _SslChannelState(channel1_length)
        self._channel2 = _SslChannelState(channel2_length)
        self._stoch_rsi = _StochRsiState(
            rsi_length,
            stochastic_length,
            k_smoothing,
            d_smoothing,
        )

    def update(self, high: float, low: float, close: float) -> _SignalValues:
        """Return values aligned to one completed source bar."""
        channel1 = self._channel1.update(high, low, close, self.use_wicks)
        channel2 = self._channel2.update(high, low, close, self.use_wicks)
        stochastic_k, stochastic_d = self._stoch_rsi.update(close)
        return _SignalValues(channel1, channel2, stochastic_k, stochastic_d)

    def reset(self) -> None:
        self.__init__(
            self.channel1_length,
            self.channel2_length,
            self.rsi_length,
            self.stochastic_length,
            self.k_smoothing,
            self.d_smoothing,
            self.use_wicks,
        )


STRATEGY_SLUG = "ssl-channel-stoch-rsi"


class SslChannelStochRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the SSL Channel and Stochastic RSI strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel1_length: PositiveInt = 200
    channel2_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    k_smoothing: PositiveInt = 3
    d_smoothing: PositiveInt = 3
    take_profit_percent: PositiveFloat = 10000.0
    stop_loss_percent: PositiveFloat = 10000.0
    use_wicks: bool = False
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01223
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.016


class SslChannelStochRsi(Strategy):
    """Port of the FMZ SSL Channel and Stochastic RSI strategy.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot. The source fixed ``quantity`` 20
    maps to ``order_fraction`` 0.01223 at venue leverage 1 (20 HYPE at the 61.133 USDT
    median daily close of 2026-05-22..2026-08-20). The source reversed with one netting
    order of twice the quantity; a signal against an open position now closes it
    reduce-only first and opens the new side only in ``on_position_closed`` once flat with
    nothing pending. The source 10000% percentage exits are inert, so ``stop_loss_pct``
    closes when a completed bar breaches that distance from the actual average entry (also
    after a restart); a net position without a strategy position record is closed. Exits
    latch (cancel orders, reduce-only close) until flat with nothing pending; no entry on
    that path.
    """

    def __init__(self, config: SslChannelStochRsiConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_percent < 0.01:
            raise ValueError("stop_loss_percent must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            config.channel1_length,
            config.channel2_length,
            config.rsi_length,
            config.stochastic_length,
            config.k_smoothing,
            config.d_smoothing,
            config.use_wicks,
        )
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        values = self._update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._exit_touched(bar)
            or self._risk_exit_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            self._clear_exit_levels()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        side = self._signal_side(values)
        if side is None or self._has_pending():
            return
        self._apply_signal(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _update(self, bar: Bar) -> _SignalValues:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    @staticmethod
    def _signal_side(values: _SignalValues) -> OrderSide | None:
        """Preserve Pine precedence: channel one bypasses the oscillator filter."""
        channel1_long = values.channel1.state == 1 and values.channel1.previous_state == -1
        channel1_short = values.channel1.state == -1 and values.channel1.previous_state == 1
        channel2_long = values.channel2.state == 1 and values.channel2.previous_state == -1
        channel2_short = values.channel2.state == -1 and values.channel2.previous_state == 1
        oscillator_long = (
            values.stochastic_k is not None
            and values.stochastic_d is not None
            and values.stochastic_k < 20.0
            and values.stochastic_d < 20.0
        )
        oscillator_short = (
            values.stochastic_k is not None
            and values.stochastic_d is not None
            and values.stochastic_k > 80.0
            and values.stochastic_d > 80.0
        )
        if channel1_long or (channel2_long and oscillator_long):
            return OrderSide.BUY
        if channel1_short or (channel2_short and oscillator_short):
            return OrderSide.SELL
        return None

    def _apply_signal(
        self, side: OrderSide, reference_price: float, *, is_long: bool, is_short: bool,
    ) -> None:
        already_same_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if already_same_side:
            return
        if is_long or is_short:
            self._flip(side, reference_price)
            return
        self._enter(side, reference_price)

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._stop_price, self._take_profit_price = self._exit_levels(
            side,
            reference_price,
            float(self.config.stop_loss_percent),
            float(self.config.take_profit_percent),
        )

    @staticmethod
    def _exit_levels(
        side: OrderSide,
        reference_price: float,
        stop_loss_percent: float,
        take_profit_percent: float,
    ) -> tuple[float, float]:
        """Return percentage exit levels measured from the entry signal price."""
        stop_ratio = stop_loss_percent / 100.0
        profit_ratio = take_profit_percent / 100.0
        if side == OrderSide.BUY:
            return reference_price * (1.0 - stop_ratio), reference_price * (1.0 + profit_ratio)
        return reference_price * (1.0 + stop_ratio), reference_price * (1.0 - profit_ratio)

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._clear_exit_levels()
        self._exit_pending = False
        self._deferred_entry = None

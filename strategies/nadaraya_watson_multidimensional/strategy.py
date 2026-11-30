from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp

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


STRATEGY_SLUG = "nadaraya-watson-multidimensional"


def nadaraya_watson(values: list[float], bandwidth: float) -> float:
    """Apply the source strategy's backward Gaussian kernel to one window."""
    if not values:
        raise ValueError("values must not be empty")
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be positive")
    length = len(values)
    weights = [
        exp(-0.5 * (offset / bandwidth) ** 2)
        for offset in range(length)
    ]
    return sum(weight * value for weight, value in zip(weights, values)) / sum(weights)


def crossover_signal(
    *,
    previous_value: float | None,
    previous_reference: float | None,
    value: float,
    reference: float,
    close: float,
    trend_average: float,
    rsi: float,
    rsi_filter_level: int,
) -> str | None:
    """Return the filtered crossing direction used by the FMZ source."""
    if previous_value is None or previous_reference is None:
        return None
    crossed_up = previous_value <= previous_reference and value > reference
    crossed_down = previous_value >= previous_reference and value < reference
    if crossed_up and close > trend_average and rsi > rsi_filter_level:
        return "LONG"
    if crossed_down and close < trend_average and rsi < rsi_filter_level:
        return "SHORT"
    return None


def protective_exit_hit(
    *,
    high: float,
    low: float,
    entry: float,
    is_long: bool,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> bool:
    """Return whether a completed bar touched the source stop or target."""
    if entry <= 0.0 or high <= 0.0 or low <= 0.0 or high < low:
        return False
    # Scaled by 100 so boundary touches are not lost to float rounding.
    if is_long:
        return (
            low * 100.0 <= entry * (100.0 - stop_loss_pct)
            or high * 100.0 >= entry * (100.0 + take_profit_pct)
        )
    return (
        high * 100.0 >= entry * (100.0 + stop_loss_pct)
        or low * 100.0 <= entry * (100.0 - take_profit_pct)
    )


class _WilderAverage:
    """Maintain Pine-compatible Wilder smoothing with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class MultidimensionalSignal:
    """Calculate the completed-bar signal without depending on engine state."""

    def __init__(
        self,
        *,
        w_technical: float,
        w_emotional: float,
        w_extrasensory: float,
        w_intentional: float,
        smooth_length: int,
        bandwidth: float,
        trend_length: int,
        rsi_filter_level: int,
    ) -> None:
        self.w_technical = w_technical
        self.w_emotional = w_emotional
        self.w_extrasensory = w_extrasensory
        self.w_intentional = w_intentional
        self.smooth_length = smooth_length
        self.bandwidth = bandwidth
        self.trend_length = trend_length
        self.rsi_filter_level = rsi_filter_level
        self._closes: deque[float] = deque(maxlen=max(50, trend_length))
        self._technical: deque[float] = deque(maxlen=smooth_length)
        self._emotional: deque[float] = deque(maxlen=smooth_length)
        self._extrasensory: deque[float] = deque(maxlen=smooth_length)
        self._intentional: deque[float] = deque(maxlen=smooth_length)
        self._integrated: deque[float] = deque(maxlen=10)
        self._rsi_gain = _WilderAverage(14)
        self._rsi_loss = _WilderAverage(14)
        self._atr = _WilderAverage(14)
        self._previous_close: float | None = None
        self._previous_integrated: float | None = None
        self._previous_reference: float | None = None
        self._bar_count = 0

    def update(self, *, high: float, low: float, close: float) -> str | None:
        """Consume one completed bar and return ``LONG``, ``SHORT``, or ``None``."""
        if close <= 0.0 or high < low:
            raise ValueError("bar prices are invalid")
        previous_close = self._previous_close
        self._closes.append(close)
        self._technical.append(close)

        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
            change = close - previous_close
            average_gain = self._rsi_gain.update(max(change, 0.0))
            average_loss = self._rsi_loss.update(max(-change, 0.0))
        else:
            average_gain = None
            average_loss = None
        atr = self._atr.update(true_range)
        self._previous_close = close
        self._bar_count += 1

        rsi = self._rsi(average_gain, average_loss)
        if rsi is not None:
            self._emotional.append(rsi / 100.0)
        if atr is not None:
            self._extrasensory.append(atr / close)
        if len(self._closes) >= 50:
            intentional_average = sum(list(self._closes)[-50:]) / 50.0
            self._intentional.append((close - intentional_average) / close)

        required = self.smooth_length
        dimensions_ready = all(
            len(series) == required
            for series in (
                self._technical,
                self._emotional,
                self._extrasensory,
                self._intentional,
            )
        )
        if self._bar_count - 1 < required or not dimensions_ready:
            return None

        integrated = (
            self.w_technical * nadaraya_watson(list(self._technical), self.bandwidth)
            + self.w_emotional * nadaraya_watson(list(self._emotional), self.bandwidth)
            + self.w_extrasensory * nadaraya_watson(list(self._extrasensory), self.bandwidth)
            + self.w_intentional * nadaraya_watson(list(self._intentional), self.bandwidth)
        )
        self._integrated.append(integrated)
        if len(self._integrated) < 10:
            self._previous_integrated = integrated
            return None

        reference = sum(self._integrated) / 10.0
        if len(self._closes) < self.trend_length or rsi is None:
            self._previous_integrated = integrated
            self._previous_reference = reference
            return None
        trend_average = sum(list(self._closes)[-self.trend_length :]) / self.trend_length
        signal = crossover_signal(
            previous_value=self._previous_integrated,
            previous_reference=self._previous_reference,
            value=integrated,
            reference=reference,
            close=close,
            trend_average=trend_average,
            rsi=rsi,
            rsi_filter_level=self.rsi_filter_level,
        )
        self._previous_integrated = integrated
        self._previous_reference = reference
        return signal

    @staticmethod
    def _rsi(average_gain: float | None, average_loss: float | None) -> float | None:
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    def reset(self) -> None:
        self.__init__(
            w_technical=self.w_technical,
            w_emotional=self.w_emotional,
            w_extrasensory=self.w_extrasensory,
            w_intentional=self.w_intentional,
            smooth_length=self.smooth_length,
            bandwidth=self.bandwidth,
            trend_length=self.trend_length,
            rsi_filter_level=self.rsi_filter_level,
        )


class NadarayaWatsonMultidimensionalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ PineScript inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    w_technical: float = 0.4
    w_emotional: float = 0.2
    w_extrasensory: float = 0.2
    w_intentional: float = 0.2
    smooth_length: PositiveInt = 20
    bandwidth: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 3.0
    trend_length: PositiveInt = 200
    rsi_filter_level: int = 50
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class NadarayaWatsonMultidimensional(Strategy):
    """Trade filtered crossings of a multidimensional Nadaraya-Watson signal.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the source sent one combined
    reversal order). The source percent stop-loss and take-profit from the actual average
    entry are kept, also after a restart; a net position without a strategy position record
    is closed. Protective exits latch until flat with nothing pending.
    """

    def __init__(self, config: NadarayaWatsonMultidimensionalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self._validate_config()
        self.instrument: Instrument | None = None
        self.signal = MultidimensionalSignal(
            w_technical=config.w_technical,
            w_emotional=config.w_emotional,
            w_extrasensory=config.w_extrasensory,
            w_intentional=config.w_intentional,
            smooth_length=config.smooth_length,
            bandwidth=float(config.bandwidth),
            trend_length=config.trend_length,
            rsi_filter_level=config.rsi_filter_level,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if not 30 <= self.config.rsi_filter_level <= 70:
            raise ValueError("rsi_filter_level must be between 30 and 70")
        if self.config.smooth_length < 5:
            raise ValueError("smooth_length must be at least 5")
        if self.config.trend_length < 50:
            raise ValueError("trend_length must be at least 50")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required_bars = max(self.config.trend_length, 50 + self.config.smooth_length + 8)
        required_time = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required_time:
            raise ValueError(f"warmup_days only provides {available}, need at least {required_time}")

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if signal == "LONG" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, bar.close.as_double())
            else:
                self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal == "SHORT" and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, bar.close.as_double())
            else:
                self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        return self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source stop/target from the actual average entry; no record means exit."""
        entry = self._average_entry_price()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return protective_exit_hit(
            high=high,
            low=low,
            entry=entry,
            is_long=is_long,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        )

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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._position_quantity(price)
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

    def _position_quantity(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signal.reset()

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None

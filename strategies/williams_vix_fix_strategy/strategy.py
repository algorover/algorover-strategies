from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "williams-vix-fix-strategy"


@dataclass(frozen=True)
class _SignalResult:
    """Return structure for signals calculated from one completed source bar."""

    enter_long: bool
    close_long: bool
    wvf: float | None
    stochastic_k: float | None
    stochastic_d: float | None


class _SignalState:
    """Reproduce the Pine series calculations and their bar alignment."""

    def __init__(
        self,
        stochastic_length: int,
        stochastic_k_smoothing: int,
        stochastic_d_smoothing: int,
        stochastic_overbought: float,
        wvf_lookback: int,
        band_length: int,
        band_multiplier: float,
        percentile_lookback: int,
        percentile_factor: float,
        long_term_lookback: int,
        medium_term_lookback: int,
        price_strength_lookback: int,
    ) -> None:
        self.stochastic_length = stochastic_length
        self.stochastic_k_smoothing = stochastic_k_smoothing
        self.stochastic_d_smoothing = stochastic_d_smoothing
        self.stochastic_overbought = stochastic_overbought
        self.wvf_lookback = wvf_lookback
        self.band_length = band_length
        self.band_multiplier = band_multiplier
        self.percentile_lookback = percentile_lookback
        self.percentile_factor = percentile_factor
        self.long_term_lookback = long_term_lookback
        self.medium_term_lookback = medium_term_lookback
        self.price_strength_lookback = price_strength_lookback
        close_capacity = max(
            wvf_lookback,
            long_term_lookback + 1,
            medium_term_lookback + 1,
            price_strength_lookback + 1,
        )
        self._closes: deque[float] = deque(maxlen=close_capacity)
        self._highs: deque[float] = deque(maxlen=stochastic_length)
        self._lows: deque[float] = deque(maxlen=stochastic_length)
        self._raw_stochastic: deque[float] = deque(maxlen=stochastic_k_smoothing)
        self._stochastic_k_values: deque[float] = deque(maxlen=stochastic_d_smoothing)
        self._wvf_values: deque[float] = deque(maxlen=max(band_length, percentile_lookback))
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._previous_wvf: float | None = None
        self._previous_upper_band: float | None = None
        self._previous_range_high: float | None = None
        self._previous_k: float | None = None
        self._previous_d: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> _SignalResult:
        """Update one bar and return entry and exit decisions for that bar."""
        prior_closes = list(self._closes)
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        stochastic_k, stochastic_d = self._stochastic(close)
        wvf = self._wvf(low)
        upper_band, range_high = self._wvf_thresholds(wvf)

        previous_extreme = (
            self._previous_wvf is not None
            and self._previous_upper_band is not None
            and self._previous_range_high is not None
            and (
                self._previous_wvf >= self._previous_upper_band
                or self._previous_wvf >= self._previous_range_high
            )
        )
        below_current_thresholds = (
            wvf is not None
            and upper_band is not None
            and range_high is not None
            and wvf < upper_band
            and wvf < range_high
        )
        filtered = previous_extreme and below_current_thresholds
        filtered_aggressive = previous_extreme and not below_current_thresholds

        enough_price_history = len(prior_closes) >= self.long_term_lookback
        price_action = False
        if enough_price_history:
            below_prior_price = (
                close < prior_closes[-self.long_term_lookback]
                or close < prior_closes[-self.medium_term_lookback]
            )
            stronger_than_prior = close > prior_closes[-self.price_strength_lookback]
            filtered_range = (
                self._previous_low is not None
                and self._previous_high is not None
                and low > self._previous_low
                and close > self._previous_high
            )
            aggressive_range = (
                len(prior_closes) >= 1
                and close > prior_closes[-1]
                and close > open_price
            )
            price_action = stronger_than_prior and below_prior_price and (
                (filtered_range and filtered) or (aggressive_range and filtered_aggressive)
            )

        close_long = (
            stochastic_k is not None
            and stochastic_d is not None
            and self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k <= self._previous_d
            and stochastic_k > stochastic_d
            and stochastic_k > self.stochastic_overbought
        )

        self._previous_low = low
        self._previous_high = high
        self._previous_wvf = wvf
        self._previous_upper_band = upper_band
        self._previous_range_high = range_high
        self._previous_k = stochastic_k
        self._previous_d = stochastic_d
        return _SignalResult(price_action, close_long, wvf, stochastic_k, stochastic_d)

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
        self._stochastic_k_values.append(k)
        if len(self._stochastic_k_values) < self.stochastic_d_smoothing:
            return k, None
        return k, sum(self._stochastic_k_values) / self.stochastic_d_smoothing

    def _wvf(self, low: float) -> float | None:
        if len(self._closes) < self.wvf_lookback:
            return None
        highest_close = max(list(self._closes)[-self.wvf_lookback :])
        if highest_close == 0.0:
            return 0.0
        value = 100.0 * (highest_close - low) / highest_close
        self._wvf_values.append(value)
        return value

    def _wvf_thresholds(self, wvf: float | None) -> tuple[float | None, float | None]:
        if wvf is None:
            return None, None
        values = list(self._wvf_values)
        upper_band = None
        if len(values) >= self.band_length:
            band_values = values[-self.band_length :]
            mean = sum(band_values) / self.band_length
            variance = sum((value - mean) ** 2 for value in band_values) / self.band_length
            upper_band = mean + self.band_multiplier * sqrt(variance)
        range_high = None
        if len(values) >= self.percentile_lookback:
            range_high = max(values[-self.percentile_lookback :]) * self.percentile_factor
        return upper_band, range_high

    def reset(self) -> None:
        self.__init__(
            self.stochastic_length,
            self.stochastic_k_smoothing,
            self.stochastic_d_smoothing,
            self.stochastic_overbought,
            self.wvf_lookback,
            self.band_length,
            self.band_multiplier,
            self.percentile_lookback,
            self.percentile_factor,
            self.long_term_lookback,
            self.medium_term_lookback,
            self.price_strength_lookback,
        )


class WilliamsVixFixStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    stochastic_overbought: PositiveFloat = 80.0
    stochastic_oversold: PositiveFloat = 20.0
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_smoothing: PositiveInt = 3
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    wvf_lookback: PositiveInt = 22
    band_length: PositiveInt = 20
    band_multiplier: PositiveFloat = 2.0
    percentile_lookback: PositiveInt = 50
    percentile_factor: PositiveFloat = 0.85
    long_term_lookback: PositiveInt = 40
    medium_term_lookback: PositiveInt = 14
    price_strength_lookback: PositiveInt = 3
    pyramiding: PositiveInt = 9
    warmup_days: PositiveInt = 72
    stop_loss_pct: PositiveFloat = 15.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.05807635


class WilliamsVixFixStrategy(Strategy):
    """Bar-based port of the FMZ Williams Vix Fix strategy.

    V3: each pyramid entry (at most ``pyramiding`` legs per position, as in the
    source) is sized separately from ``initial_capital x leverage x order_fraction``
    by the shared sizing call, which counts the open legs and reserved opening
    orders against the Runtime current-equity exposure cap. An added
    ``stop_loss_pct`` from the actual average fill closes the whole position
    reduce-only through a persistent exit latch.
    """

    def __init__(self, config: WilliamsVixFixStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.pyramiding) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x pyramiding exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            config.stochastic_length,
            config.stochastic_k_smoothing,
            config.stochastic_d_smoothing,
            config.stochastic_overbought,
            config.wvf_lookback,
            config.band_length,
            config.band_multiplier,
            config.percentile_lookback,
            config.percentile_factor,
            config.long_term_lookback,
            config.medium_term_lookback,
            config.price_strength_lookback,
        )
        self._entry_count = 0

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
        result = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            self._entry_count = 0
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return
        if result.close_long and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
            return
        if not self.portfolio.is_net_long(self.config.instrument_id):
            self._entry_count = 0
        if result.enter_long and self._entry_count < self.config.pyramiding:
            self._submit_long(bar.close.as_double())

    def _update(self, bar: Bar) -> _SignalResult:
        return self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _submit_long(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )
        self._entry_count += 1

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _stop_hit(self, low: float) -> bool:
        """Long percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # Net position without a long strategy record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._entry_count = 0
        self._exit_pending = False

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "dual-indicator-filtered-buy-signal"


@dataclass(frozen=True)
class _SignalResult:
    """Decisions and observable indicator values for one completed bar."""

    enter_long: bool
    close_long: bool
    wvf: float | None
    stochastic_k: float | None
    stochastic_d: float | None


class _SignalState:
    """Calculate the Pine series in source-bar order without lookahead."""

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
        """Advance one completed bar and return its entry and exit signals."""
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

        enter_long = False
        required_price_history = max(
            self.long_term_lookback,
            self.medium_term_lookback,
            self.price_strength_lookback,
            1,
        )
        if len(prior_closes) >= required_price_history:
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
            aggressive_range = close > prior_closes[-1] and close > open_price
            enter_long = stronger_than_prior and below_prior_price and (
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
        return _SignalResult(enter_long, close_long, wvf, stochastic_k, stochastic_d)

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
        """Clear all series while preserving configured source parameters."""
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


class DualIndicatorFilteredBuySignalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving all representable FMZ numeric defaults."""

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
    warmup_days: PositiveInt = 72
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class DualIndicatorFilteredBuySignalStrategy(Strategy):
    """Daily long-only port of the FMZ filtered buy signal strategy.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualIndicatorFilteredBuySignalStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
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
        if self._risk_exit_active(bar) or self._has_pending():
            return
        if result.close_long and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if result.enter_long and not self.portfolio.is_net_long(self.config.instrument_id):
            self._rebalance(1, bar.close.as_double())

    def _update(self, bar: Bar) -> _SignalResult:
        return self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assumes flat."""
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

    def _rebalance(self, desired: int, close: float) -> None:
        """Target stance: 0 flattens; an opposite side closes first and opens on close."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Apply the loss exit and the persistent exit latch; True while exiting."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if not self._exit_pending:
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss check against the actual average fill (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_position_closed(self, event) -> None:
        """Open a deferred flip only once actually flat with no pending orders."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()

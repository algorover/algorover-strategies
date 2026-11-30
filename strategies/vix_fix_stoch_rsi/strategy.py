from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vix-fix-stoch-rsi"


class VixFixStochRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    stoch_overbought: float = 80.0
    stoch_oversold: float = 20.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    wvf_lookback: PositiveInt = 22
    band_length: PositiveInt = 20
    band_multiplier: PositiveFloat = 2.0
    percentile_lookback: PositiveInt = 50
    percentile_factor: PositiveFloat = 0.85
    long_term_lookback: PositiveInt = 40
    medium_term_lookback: PositiveInt = 14
    price_strength: PositiveInt = 3
    max_entries: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.03
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33


def entry_signal(
    *,
    open_price: float,
    high_previous: float,
    low: float,
    low_previous: float,
    close: float,
    close_previous: float,
    close_strength: float,
    close_long_term: float,
    close_medium_term: float,
    wvf: float,
    upper_band: float,
    range_high: float,
    previous_wvf: float,
    previous_upper_band: float,
    previous_range_high: float,
) -> bool:
    """Return the union of the source filtered and aggressive entries."""

    previous_spike = (
        previous_wvf >= previous_upper_band or previous_wvf >= previous_range_high
    )
    below_both = wvf < upper_band and wvf < range_high
    price_recovery = close > close_strength and (
        close < close_long_term or close < close_medium_term
    )
    filtered = (
        low > low_previous
        and close > high_previous
        and price_recovery
        and previous_spike
        and below_both
    )
    aggressive = (
        close > close_previous
        and close > open_price
        and price_recovery
        and previous_spike
        and not below_both
    )
    return filtered or aggressive


def exit_signal(
    *, previous_k: float, previous_d: float, k: float, d: float, overbought: float
) -> bool:
    """Match Pine crossover semantics for the stochastic long exit."""

    return previous_k <= previous_d and k > d and k > overbought


class VixFixStochRsi(Strategy):
    """Long-only Williams Vix Fix entries with a stochastic crossover exit.

    The FMZ source calculates RSI and several display flags but does not use them
    in orders. They therefore do not alter the executable signal path in this port.
    Source ``period: 1d`` maps to ``1-DAY-LAST-EXTERNAL``. At most ``max_entries``
    (nine) entries are open at once, matching Pine pyramiding.

    Changelog 2026-09-26: Strategy Refactor V3. Each entry is one managed
    ``order_fraction`` leg (legacy three percent of account balance -> leverage 1 x
    order_fraction 0.03 of initial capital) sized against the Runtime exposure
    snapshot; ``order_fraction x max_entries <= max_total_exposure_fraction`` is
    validated. Added a percent loss exit from the actual average fill
    (``stop_loss_pct``) on completed bars with a reduce-only exit latch.
    """

    def __init__(self, config: VixFixStochRsiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_entries > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.percentile_factor > 1.0:
            raise ValueError("percentile_factor must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.smooth_d),
            int(config.smooth_k),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        history_length = max(
            int(config.wvf_lookback),
            int(config.long_term_lookback) + 1,
            int(config.medium_term_lookback) + 1,
            int(config.price_strength) + 1,
        )
        self._highs: deque[float] = deque(maxlen=history_length)
        self._lows: deque[float] = deque(maxlen=history_length)
        self._closes: deque[float] = deque(maxlen=history_length)
        self._wvfs: deque[float] = deque(maxlen=int(config.percentile_lookback))
        self._upper_bands: deque[float] = deque(maxlen=2)
        self._range_highs: deque[float] = deque(maxlen=2)
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._entry_count = 0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long and not self._has_pending():
            self._entry_count = 0
        elif is_long and self._entry_count == 0:
            # Restart with an open position: it holds at least one entry.
            self._entry_count = 1

        enter_long, close_long = self._advance(bar, trade=True)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        stop_hit = in_position and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
        elif enter_long and self._entry_count < int(self.config.max_entries):
            if self._enter(bar.close.as_double()):
                self._entry_count += 1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._stoch.update_raw(high, low, close)
        k = float(self._stoch.value_k) if self._stoch.initialized else None
        d = float(self._stoch.value_d) if self._stoch.initialized else None
        close_long = False
        if (
            trade
            and k is not None
            and d is not None
            and self._previous_k is not None
            and self._previous_d is not None
        ):
            close_long = exit_signal(
                previous_k=self._previous_k,
                previous_d=self._previous_d,
                k=k,
                d=d,
                overbought=float(self.config.stoch_overbought),
            )
        if k is not None and d is not None:
            self._previous_k = k
            self._previous_d = d

        prior_highs = list(self._highs)
        prior_lows = list(self._lows)
        prior_closes = list(self._closes)
        highest_close = max((prior_closes + [close])[-int(self.config.wvf_lookback) :])
        wvf = ((highest_close - low) / highest_close) * 100.0 if highest_close else 0.0
        candidate_wvfs = list(self._wvfs) + [wvf]
        band_values = candidate_wvfs[-int(self.config.band_length) :]
        upper_band = None
        if len(band_values) == int(self.config.band_length):
            mean = sum(band_values) / len(band_values)
            variance = sum((value - mean) ** 2 for value in band_values) / len(band_values)
            upper_band = mean + float(self.config.band_multiplier) * sqrt(variance)
        range_high = None
        range_values = candidate_wvfs[-int(self.config.percentile_lookback) :]
        if len(range_values) == int(self.config.percentile_lookback):
            range_high = max(range_values) * float(self.config.percentile_factor)

        enter_long = False
        required_close_index = max(
            int(self.config.price_strength),
            int(self.config.long_term_lookback),
            int(self.config.medium_term_lookback),
        )
        if (
            trade
            and upper_band is not None
            and range_high is not None
            and self._upper_bands
            and self._range_highs
            and self._wvfs
            and prior_highs
            and prior_lows
            and len(prior_closes) >= required_close_index
        ):
            enter_long = entry_signal(
                open_price=open_price,
                high_previous=prior_highs[-1],
                low=low,
                low_previous=prior_lows[-1],
                close=close,
                close_previous=prior_closes[-1],
                close_strength=prior_closes[-int(self.config.price_strength)],
                close_long_term=prior_closes[-int(self.config.long_term_lookback)],
                close_medium_term=prior_closes[-int(self.config.medium_term_lookback)],
                wvf=wvf,
                upper_band=upper_band,
                range_high=range_high,
                previous_wvf=self._wvfs[-1],
                previous_upper_band=self._upper_bands[-1],
                previous_range_high=self._range_highs[-1],
            )

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._wvfs.append(wvf)
        if upper_band is not None:
            self._upper_bands.append(upper_band)
        if range_high is not None:
            self._range_highs.append(range_high)
        return enter_long, close_long

    def _stop_hit(self, low: float) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._entry_count = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
        """Size one entry leg from the Runtime snapshot; never assume flat or read balance."""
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._wvfs.clear()
        self._upper_bands.clear()
        self._range_highs.clear()
        self._previous_k = None
        self._previous_d = None
        self._entry_count = 0
        self._exit_pending = False

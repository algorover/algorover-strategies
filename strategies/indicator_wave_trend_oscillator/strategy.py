from __future__ import annotations

from dataclasses import dataclass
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

STRATEGY_SLUG = "indicator-wave-trend-oscillator"


@dataclass(frozen=True)
class WaveTrendState:
    """Immutable EMA state returned after one completed source bar."""

    esa: float
    deviation: float
    wt1: float | None


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Return one EMA update, seeding the series with its first value."""
    if period < 1:
        raise ValueError("period must be at least 1")
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def update_wave_trend(
    previous: WaveTrendState | None,
    *,
    high: float,
    low: float,
    close: float,
    channel_length: int,
    average_length: int,
) -> WaveTrendState:
    """Return the WaveTrend EMA state for one completed HLC3 bar.

    A zero deviation makes the Pine CI expression undefined. In that case the
    oscillator remains unavailable until a later bar produces positive
    deviation, matching the source series' missing-value behavior.
    """
    typical_price = (high + low + close) / 3.0
    prior_esa = previous.esa if previous is not None else None
    esa = ema_next(prior_esa, typical_price, channel_length)
    prior_deviation = previous.deviation if previous is not None else None
    deviation = ema_next(prior_deviation, abs(typical_price - esa), channel_length)
    if deviation <= 0.0:
        return WaveTrendState(esa=esa, deviation=deviation, wt1=None)
    channel_index = (typical_price - esa) / (0.015 * deviation)
    prior_wt1 = previous.wt1 if previous is not None else None
    wt1 = ema_next(prior_wt1, channel_index, average_length)
    return WaveTrendState(esa=esa, deviation=deviation, wt1=wt1)


def threshold_signal(wt1: float, overbought_level_1: float, oversold_level_1: float) -> OrderSide | None:
    """Return the source order side, with the short condition taking priority."""
    if wt1 > overbought_level_1:
        return OrderSide.SELL
    if wt1 < oversold_level_1:
        return OrderSide.BUY
    return None


class IndicatorWaveTrendOscillatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ WaveTrend threshold strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 10
    average_length: PositiveInt = 21
    overbought_level_1: float = 60.0
    overbought_level_2: float = 53.0
    oversold_level_1: float = -60.0
    oversold_level_2: float = -53.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class IndicatorWaveTrendOscillator(Strategy):
    """Bar-based port of FMZ strategy 361521.

    The strategy sells while WT1 is above the first overbought level and buys
    while WT1 is below the first oversold level. A same-side signal keeps the
    existing position unchanged and positions persist through the neutral zone.

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot. The source's
    single net reversal order is replaced by a reduce-only close first; the new
    side opens in ``on_position_closed`` once flat with no pending orders, and a
    deferred reversal is dropped at the next bar. The source defines no
    stop-loss or take-profit; the added ``stop_loss_pct`` loss exit closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel orders, keep closing) until flat
    with nothing pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: IndicatorWaveTrendOscillatorConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._wave_trend: WaveTrendState | None = None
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
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update_indicator(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if self._wave_trend is None or self._wave_trend.wt1 is None or self._has_pending_orders():
            return
        side = threshold_signal(
            self._wave_trend.wt1,
            self.config.overbought_level_1,
            self.config.oversold_level_1,
        )
        if side is not None:
            self._submit_target(side, bar.close.as_double())

    def _update_indicator(self, bar: Bar) -> None:
        self._wave_trend = update_wave_trend(
            self._wave_trend,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            channel_length=self.config.channel_length,
            average_length=self.config.average_length,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_target(self, side: OrderSide, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._wave_trend = None
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "range-low-retracement-pullback"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


class RangeLowRetracementPullbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_window: PositiveInt = 22
    stats_window: PositiveInt = 20
    band_high_window: PositiveInt = 50
    lower_band_scale: PositiveFloat = 0.85
    stdev_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RangeLowRetracementPullback(Strategy):
    """Pullback from elevated range-low metric on regular hourly bars.

    FMZ index 2959 — 基于renko股票日内低点回撤的stock日内交易策略Intraday-Trading-Strategy-for-Stocks-Based-on-Renko-Low-Point-Retracement.md.
    Source Renko bricks are unavailable; ``Situacion = (highest(close,22)-low)/highest(close,22)*100``
    is computed on ordinary OHLC bars (crypto 1-hour substitute). Long when prior bar
    was above either band and current bar falls below both on a bullish candle; exit
    when ``close < open``.

    Changelog 2026-09-26: Strategy Refactor V3. One long position sized by the
    shared managed capital-fraction decision against the Runtime exposure
    snapshot (``order_fraction`` 0.3 of initial capital x leverage 1 replaces the
    account-balance ``notional_fraction`` 0.3). Added ``stop_loss_pct`` loss exit
    from the actual average fill on completed bars; it, or a position without an
    average entry (e.g. after a restart), cancels open orders and latches
    reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: RangeLowRetracementPullbackConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        rw = int(config.range_window)
        sw = int(config.stats_window)
        hw = int(config.band_high_window)
        self._highs: deque[float] = deque(maxlen=rw)
        self._situacion_band: deque[float] = deque(maxlen=hw)
        self._sma = SimpleMovingAverage(sw)
        self._stdev_window: deque[float] = deque(maxlen=sw)
        self._prev_situacion: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        bands = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (
            not self.portfolio.is_flat(self.config.instrument_id) and self._stop_required(bar)
        ):
            self._latch_exit()
            return
        if bands is None or self._has_pending():
            return
        upper, lower, prev_upper, prev_lower, prev_situacion, situacion = bands
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        if is_long and close < open_:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long:
            return
        was_extended = prev_situacion is not None and prev_upper is not None and prev_lower is not None
        if not was_extended:
            return
        dropped_below = situacion < upper and situacion < lower
        was_above = prev_situacion >= prev_upper or prev_situacion >= prev_lower
        if was_above and dropped_below and close > open_:
            self._enter(close)

    def _advance(self, bar: Bar) -> tuple[float, float, float | None, float | None, float | None, float] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._highs.append(close)
        if len(self._highs) < int(self.config.range_window):
            return None
        highest = max(self._highs)
        if highest <= 0.0:
            return None
        situacion = (highest - low) / highest * 100.0
        self._sma.update_raw(situacion)
        self._stdev_window.append(situacion)
        if not self._sma.initialized or len(self._stdev_window) < int(self.config.stats_window):
            self._prev_situacion = situacion
            return None
        stdev = pstdev(self._stdev_window)
        upper = self._sma.value + float(self.config.stdev_multiplier) * stdev
        self._situacion_band.append(situacion)
        if len(self._situacion_band) < int(self.config.band_high_window):
            self._prev_situacion = situacion
            return None
        lower = max(self._situacion_band) * float(self.config.lower_band_scale)
        prev_situacion = self._prev_situacion
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._prev_situacion = situacion
        self._prev_upper = upper
        self._prev_lower = lower
        return upper, lower, prev_upper, prev_lower, prev_situacion, situacion

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._situacion_band.clear()
        self._sma.reset()
        self._stdev_window.clear()
        self._prev_situacion = None
        self._prev_upper = None
        self._prev_lower = None

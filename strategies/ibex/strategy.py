from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ibex"


def _short_stop_hit(avg_entry_price: float | None, high: float, stop_loss_pct: float) -> bool:
    """Short stop from the actual average fill; an unknown entry price fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class IbexConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Daily breakdown-continuation short with a moving-average reclaim exit."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    breakdown_period: PositiveInt = 10
    exit_ema_period: PositiveInt = 10
    atr_period: PositiveInt = 14
    trail_atr_mult: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Ibex(Strategy):
    """Short-side breakdown continuation on daily bars.

    A short opens when the daily close undercuts the lowest close of the
    prior ``breakdown_period`` days, betting that broken support keeps
    falling. The position covers when the close reclaims the
    ``exit_ema_period`` EMA, or earlier if price bounces
    ``trail_atr_mult`` ATRs off the best close since entry. The strategy
    never buys; in rising markets it simply stays in cash.

    Managed runtime contract: one short position, no adds. Openings go only
    through the shared capital-fraction decision with the Runtime exposure
    snapshot (source ``notional_fraction`` 0.95 maps to ``order_fraction`` 0.95 at
    venue leverage 1). A ``stop_loss_pct`` stop from the actual average fill,
    checked on the completed daily bar high, latches a reduce-only exit (cancel
    orders, keep closing) until actually flat with no pending orders. It also
    protects a short restored without trailing state after a restart.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, loss stop and exit latch.
    """

    def __init__(self, config: IbexConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.atr = AverageTrueRange(config.atr_period)
        self.exit_ema = ExponentialMovingAverage(config.exit_ema_period)
        self._recent_closes: list[float] = []
        self._best_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._update_indicators(data)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        self.exit_ema.update_raw(close)
        self._recent_closes.append(close)
        max_history = self.config.breakdown_period + 1
        if len(self._recent_closes) > max_history:
            del self._recent_closes[:-max_history]

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        prior_low = (
            min(self._recent_closes[-self.config.breakdown_period :])
            if len(self._recent_closes) >= self.config.breakdown_period
            else None
        )
        self._update_indicators(bar)
        instrument_id = self.config.instrument_id
        if self._exit_pending or (
            self.portfolio.is_net_short(instrument_id) and self._stop_required(bar)
        ):
            self._exit_pending = True
            self._best_close = None
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if prior_low is None or not self.atr.initialized or not self.exit_ema.initialized:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        if self.portfolio.is_net_short(self.config.instrument_id):
            self._best_close = min(self._best_close or close, close)
            bounced = close > self._best_close + self.config.trail_atr_mult * self.atr.value
            reclaimed = close > self.exit_ema.value
            if bounced or reclaimed:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._best_close = None
            return

        self._best_close = None
        if close < prior_low:
            self._enter_short(close)

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _short_stop_hit(avg, bar.high.as_double(), float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_short(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self._best_close = price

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.exit_ema.reset()
        self._recent_closes.clear()
        self._best_close = None
        self._exit_pending = False

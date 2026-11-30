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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fancy-bb-upper-mid-cross-long"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FancyBbUpperMidCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 100.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FancyBbUpperMidCrossLong(Strategy):
    """Long-only Bollinger upper-band cross in, middle-band crossunder out.

    FMZ index 3746 (多元指标聚合策略Diversified-Indicators-Aggregation-Strategy.md).
    Executable Pine defaults from backtest args: ``CrossoverUpperBand`` long open and
    ``CrossunderMiddleBand`` long close on SMA middle with stdev bands (multiplier 2).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Signal close remains primary.
    Review 2026-08-17: include current bar in BB window (Pine ``sma``/``stdev``).

    Managed runtime contract: one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The Pine
    100% stop (a stop at price zero, never reachable) is replaced by an added
    ``stop_loss_pct`` percent stop, and the Pine 100% target is kept as
    ``take_profit_pct``; both are measured from the actual average fill on
    completed bars instead of resting bracket orders. A hit cancels orders and
    latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FancyBbUpperMidCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be positive")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_period))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_middle: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not self._exit_pending and (is_long or is_short) and self._exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_short=is_short,
        ):
            self._exit_pending = True
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_middle = self._prev_middle
        bands = self._advance(bar.close.as_double(), trade=True)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        if bands is None or prior_close is None or prior_upper is None or prior_middle is None:
            return

        upper, middle, _lower = bands
        close = bar.close.as_double()
        long_open = crossed_over(prior_close, prior_upper, close, upper)
        long_close = crossed_under(prior_close, prior_middle, close, middle)

        if long_close and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_open and not is_long:
            self._enter(close)

    def _exit_hit(self, high: float, low: float, *, is_short: bool) -> bool:
        """Long stop/target from the actual average fill; a missing fill or short latches an exit."""
        entry = self._average_fill()
        if entry is None or is_short:
            return True
        stop = low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))
        target = high * 100.0 >= entry * (100.0 + float(self.config.take_profit_pct))
        return stop or target

    def _bands(self) -> tuple[float, float, float] | None:
        if len(self._closes) < int(self.config.bb_period):
            return None
        values = list(self._closes)
        middle = sum(values) / len(values)
        variance = sum((v - middle) ** 2 for v in values) / len(values)
        deviation = sqrt(variance)
        mult = float(self.config.bb_mult)
        return middle + deviation * mult, middle, middle - deviation * mult

    def _advance(self, close: float, *, trade: bool) -> tuple[float, float, float] | None:
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        upper, middle, lower = bands
        if trade:
            self._prev_close = close
            self._prev_upper = upper
            self._prev_middle = middle
        return upper, middle, lower

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _enter(self, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float) -> Quantity | None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_middle = None
        self._exit_pending = False

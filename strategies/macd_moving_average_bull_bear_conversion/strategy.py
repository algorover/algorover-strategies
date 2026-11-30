from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-moving-average-bull-bear-conversion"


PositionSide = Literal["flat", "long", "short"]
EntrySide = Literal["long", "short"]


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


@dataclass(frozen=True)
class CrossRecord:
    """Store the price EMA and MACD value captured at one crossover."""

    price: float
    signal: float


@dataclass(frozen=True)
class SignalDecision:
    """Return the entry side and whether the current position must be closed."""

    entry_side: EntrySide | None
    close_position: bool


def signal_decision(
    *,
    previous_macd: float,
    previous_dea: float,
    macd: float,
    dea: float,
    previous_price_ema: float,
    previous_cross_over: CrossRecord | None,
    previous_cross_under: CrossRecord | None,
    position_side: PositionSide,
    signal_comparison_factor: float,
) -> tuple[SignalDecision, CrossRecord | None, CrossRecord | None]:
    """Evaluate one completed bar and return the decision plus retained cross records."""
    crossed_over = crossover(previous_macd, previous_dea, macd, dea)
    crossed_under = crossunder(previous_macd, previous_dea, macd, dea)

    cross_over = CrossRecord(previous_price_ema, macd) if crossed_over else previous_cross_over
    cross_under = CrossRecord(previous_price_ema, macd) if crossed_under else previous_cross_under

    # Pine clears the cross record that belongs to the opposite DEA half-plane.
    if dea > 0.0:
        cross_over = None
    else:
        cross_under = None

    entry_side: EntrySide | None = None
    if (
        macd > 0.0
        and crossed_under
        and cross_under is not None
        and previous_cross_under is not None
        and cross_under.price > previous_cross_under.price
        and cross_under.signal < previous_cross_under.signal * signal_comparison_factor
    ):
        entry_side = "short"
    elif (
        macd <= 0.0
        and crossed_over
        and cross_over is not None
        and previous_cross_over is not None
        and cross_over.price < previous_cross_over.price
        and cross_over.signal > previous_cross_over.signal * signal_comparison_factor
    ):
        entry_side = "long"

    close_position = False
    if position_side == "short":
        close_position = (
            dea < 0.0
            or crossed_over
            or (cross_under is not None and macd > cross_under.signal)
        )
    elif position_side == "long":
        close_position = (
            dea > 0.0
            or crossed_under
            or (cross_over is not None and macd < cross_over.signal)
        )

    return SignalDecision(entry_side, close_position), cross_over, cross_under


class _Macd:
    """Reproduce PineScript MACD with EMA fast, slow, and signal series."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdMovingAverageBullBearConversionStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD bull-bear conversion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 7
    price_ema_period: PositiveInt = 9
    signal_comparison_factor: PositiveFloat = 0.95
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4465


class MacdMovingAverageBullBearConversionStrategy(Strategy):
    """Bar-based migration of FMZ strategy 434702.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1 ETH mapped to an
    order fraction at the benchmark-window median price). The source one-order netting
    reversal is replaced by a reduce-only close first; the new entry is deferred until
    ``on_position_closed`` proves the account flat with no pending orders. The source has
    no loss exit; a percent stop from the actual average entry is added (restart-safe; a
    net position without a strategy position record is closed) and latches (cancel open
    orders, keep closing reduce-only) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    added average-entry percent stop and exit latch.
    """

    def __init__(self, config: MacdMovingAverageBullBearConversionStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("MACD fast period must be less than slow period")
        if config.signal_comparison_factor > 1.0:
            raise ValueError("Signal comparison factor must not exceed one")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.macd = _Macd(config.fast_period, config.slow_period, config.signal_period)
        self.price_ema = ExponentialMovingAverage(config.price_ema_period)
        self.previous_macd: float | None = None
        self.previous_dea: float | None = None
        self.cross_over: CrossRecord | None = None
        self.cross_under: CrossRecord | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[EntrySide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        position_side = self._position_side()
        decision = self._process_bar(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = position_side != "flat"
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), position_side == "long",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position_side = "flat"
        if decision is None or self._has_pending_orders():
            return

        close = bar.close.as_double()
        if decision.entry_side is not None and decision.entry_side != position_side:
            if position_side != "flat":
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (decision.entry_side, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(decision.entry_side, close)
        elif decision.close_position and position_side != "flat":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _process_bar(self, bar: Bar, *, trade: bool) -> SignalDecision | None:
        close = bar.close.as_double()
        previous_price_ema = self.price_ema.value if self.price_ema.initialized else None
        self.macd.update_raw(close)
        self.price_ema.update_raw(close)
        if not self.macd.initialized or not self.price_ema.initialized:
            return None

        macd = self.macd.line
        dea = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_dea = self.previous_dea
        self.previous_macd = macd
        self.previous_dea = dea
        if previous_macd is None or previous_dea is None or previous_price_ema is None:
            return None

        position_side = self._position_side() if trade else "flat"
        decision, self.cross_over, self.cross_under = signal_decision(
            previous_macd=previous_macd,
            previous_dea=previous_dea,
            macd=macd,
            dea=dea,
            previous_price_ema=previous_price_ema,
            previous_cross_over=self.cross_over,
            previous_cross_under=self.cross_under,
            position_side=position_side,
            signal_comparison_factor=self.config.signal_comparison_factor,
        )
        if not trade:
            return None
        return decision

    def _enter(self, side: EntrySide, price: float) -> None:
        """Submit a managed-size market entry; only called when flat."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "long"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "short"
        return "flat"

    def _has_pending_orders(self) -> bool:
        return self._has_pending()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.price_ema.reset()
        self.previous_macd = None
        self.previous_dea = None
        self.cross_over = None
        self.cross_under = None
        self._exit_pending = False
        self._deferred_entry = None

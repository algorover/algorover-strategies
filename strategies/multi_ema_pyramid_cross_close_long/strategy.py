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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-pyramid-cross-close-long"
TIER_COUNT = 4


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class MultiEmaPyramidCrossCloseLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaPyramidCrossCloseLong(Strategy):
    """Four-tier EMA crossover pyramid long with tiered closes.

    FMZ index 4254 (多重指数移动平均线交叉策略-Multi-EMA-Crossover-Strategy.md).
    Adds a tier on ``crossover(ema1,ema5)``, ``(ema3,ema10)``, ``(ema5,ema20)``,
    ``(ema10,ema40)``; closes each tier when the fast EMA falls below its slow pair.
    Bar-color ``bullishStrength`` plots are not trade filters. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. NETTING uses four tier legs instead of Pine
    ``pyramiding=4`` at 25% equity each.

    Changelog 2026-09-26: Strategy Refactor V3. Each tier (at most the source's
    four) is one ``order_fraction`` leg sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot; tiers opened
    on the same bar add the notional already submitted on that bar to the
    reserved exposure. A tier close sells the tier's recorded quantity (bounded
    by the actual position), the last open tier closes the whole position.
    Added ``stop_loss_pct`` loss exit from the actual average fill on completed
    bars; it, or a long position without recorded tiers (e.g. after a restart),
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: MultiEmaPyramidCrossCloseLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * TIER_COUNT > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 4 tiers exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._tier_qty: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema1 = ExponentialMovingAverage(1)
        self._ema3 = ExponentialMovingAverage(3)
        self._ema5 = ExponentialMovingAverage(5)
        self._ema10 = ExponentialMovingAverage(10)
        self._ema20 = ExponentialMovingAverage(20)
        self._ema40 = ExponentialMovingAverage(40)
        self._prev: dict[str, float | None] = {k: None for k in ("e1", "e3", "e5", "e10", "e20", "e40")}
        self._tier_open = [False, False, False, False]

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
        signals = self._advance(bar.close.as_double(), trade=True)
        if signals is None:
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._latch_exit()
            return
        if self._has_pending():
            return
        if not is_long and any(self._tier_open):
            # Nothing pending and flat: recorded tiers never filled or were closed.
            self._clear_tiers()
        elif is_long and not any(self._tier_open):
            # A position without recorded tiers (e.g. after a restart) is closed.
            self._latch_exit()
            return

        close = bar.close.as_double()
        entries, exits = signals
        for index, should_exit in enumerate(exits):
            if should_exit and self._tier_open[index]:
                self._close_tier(close, index)
        submitted_notional = 0.0
        for index, should_enter in enumerate(entries):
            if should_enter and not self._tier_open[index]:
                quantity = self._open_tier(close, index, submitted_notional)
                if quantity is not None:
                    self._tier_open[index] = True
                    self._tier_qty[index] = float(quantity)
                    submitted_notional += float(quantity) * close * float(self.instrument.multiplier)

    def _advance(self, close: float, *, trade: bool) -> tuple[list[bool], list[bool]] | None:
        emas = {
            "e1": self._ema1,
            "e3": self._ema3,
            "e5": self._ema5,
            "e10": self._ema10,
            "e20": self._ema20,
            "e40": self._ema40,
        }
        for ema in emas.values():
            ema.update_raw(close)
        if not all(ema.initialized for ema in emas.values()):
            if all(ema.initialized for ema in emas.values()):
                for key, ema in emas.items():
                    self._prev[key] = float(ema.value)
            return None

        values = {key: float(ema.value) for key, ema in emas.items()}
        entries = [False, False, False, False]
        exits = [False, False, False, False]
        pairs = [
            ("e1", "e5"),
            ("e3", "e10"),
            ("e5", "e20"),
            ("e10", "e40"),
        ]
        for index, (fast_key, slow_key) in enumerate(pairs):
            prev_fast = self._prev[fast_key]
            prev_slow = self._prev[slow_key]
            fast_val = values[fast_key]
            slow_val = values[slow_key]
            if prev_fast is not None and prev_slow is not None:
                entries[index] = _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            exits[index] = fast_val < slow_val

        for key, val in values.items():
            self._prev[key] = val
        if not trade:
            return None
        return entries, exits

    def _open_tier(self, price: float, tier: int, submitted_notional: float = 0.0):
        quantity = self._qty(price, submitted_notional)
        if quantity is None:
            return None
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return quantity

    def _close_tier(self, price: float, tier: int) -> None:
        """Sell the tier's recorded quantity, bounded by the actual position."""
        instrument_id = self.config.instrument_id
        self._tier_open[tier] = False
        tier_qty = self._tier_qty[tier]
        self._tier_qty[tier] = 0.0
        if not any(self._tier_open):
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        position_qty = self._position_quantity()
        raw = min(tier_qty, position_qty)
        if raw <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if float(quantity) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _position_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return sum(float(position.quantity) for position in positions if position.is_long)

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            1, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _clear_tiers(self) -> None:
        self._tier_open = [False, False, False, False]
        self._tier_qty = [0.0, 0.0, 0.0, 0.0]

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._clear_tiers()
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, submitted_notional: float = 0.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure + submitted_notional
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in (self._ema1, self._ema3, self._ema5, self._ema10, self._ema20, self._ema40):
            ema.reset()
        self._prev = {k: None for k in self._prev}
        self._tier_open = [False, False, False, False]
        self._tier_qty = [0.0, 0.0, 0.0, 0.0]
        self._exit_pending = False

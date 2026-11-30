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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "lcg-random-pct-bracket-flip"

_LCG_A = 16
_LCG_C = 10
_LCG_M = 1000


def _lcg_step(prev: int) -> int:
    return (_LCG_A * prev + _LCG_C) % _LCG_M


class LcgRandomPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    seed: PositiveInt = 200
    stop_loss_units: PositiveFloat = 30.0
    take_profit_units: PositiveFloat = 30.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class LcgRandomPctBracketFlip(Strategy):
    """Linear-congruential random direction entries with percent brackets.

    FMZ index 5632 (随机游走策略Random-Walk-Strategy.md). When flat, LCG random
    ``>= m/2`` enters long else short; brackets at ``close * units / 1000`` (3% with
    default 30). Re-enters each bar after exit. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine 100% equity sizing is replaced by managed
    ``order_fraction`` sizing.

    Randomness is deterministic: the LCG starts from config ``seed`` and advances
    once per processed bar (warmup history included); no system RNG is used.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. The source brackets are anchored at
    the entry close (rebuilt from ``avg_px_open`` after a restart without recorded
    levels) and checked on completed bars; a hit cancels open orders and closes
    reduce-only, and the source's same-bar re-entry is deferred until
    ``on_position_closed`` proves the account flat with no pending orders. A net
    position without a strategy position record is closed through a persistent exit
    latch with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    re-entry, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: LcgRandomPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if int(config.seed) >= _LCG_M:
            raise ValueError("seed must be less than LCG modulus")
        if not 1.0 <= config.stop_loss_units < 1000.0:
            raise ValueError("stop_loss_units must be at least 1 and below 1000")
        if not 1.0 <= config.take_profit_units < 1000.0:
            raise ValueError("take_profit_units must be at least 1 and below 1000")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cur_random = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        enter_long = self._advance(bar, trade=True)
        # A deferred re-entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._strategy_positions()):
            # Net position without a strategy position record: exit rather than hold unprotected.
            if self._latch_exit(in_position):
                return
            in_position = False
        close = bar.close.as_double()
        side = OrderSide.BUY if enter_long else OrderSide.SELL
        if in_position:
            if self._bracket_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long):
                # Source re-enters after the bracket exit: close first, open only once flat.
                self._deferred_entry = (side, close)
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._stop_price = self._take_profit_price = 0.0
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        """Advance the seeded LCG once per bar; return the entry direction when trading."""
        if self._cur_random == 0:
            self._cur_random = int(self.config.seed)
        else:
            self._cur_random = _lcg_step(self._cur_random)
        if not trade:
            return None
        return self._cur_random >= (_LCG_M // 2)

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        stop_pct = float(self.config.stop_loss_units) / 1000.0
        take_pct = float(self.config.take_profit_units) / 1000.0
        if side == OrderSide.BUY:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit_price = entry * (1.0 + take_pct)
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit_price = entry * (1.0 - take_pct)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without recorded bracket state: rebuild from the actual average entry.
            positions = self._strategy_positions()
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True
            self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _strategy_positions(self):
        return self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._stop_price = self._take_profit_price = 0.0
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self._set_brackets(side, price)
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
        self._cur_random = 0
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

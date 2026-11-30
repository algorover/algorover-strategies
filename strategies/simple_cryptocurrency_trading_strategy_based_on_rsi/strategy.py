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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "simple-cryptocurrency-trading-strategy-based-on-rsi"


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


def _entry_side(
    rsi_value: float,
    oversold_level: float,
    overbought_level: float,
) -> OrderSide | None:
    """Return the FMZ entry direction for a completed bar."""
    if rsi_value < oversold_level:
        return OrderSide.BUY
    if rsi_value > overbought_level:
        return OrderSide.SELL
    return None


class SimpleCryptocurrencyTradingStrategyBasedOnRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    overbought_level: PositiveFloat = 70.0
    oversold_level: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class SimpleCryptocurrencyTradingStrategyBasedOnRsi(Strategy):
    """Trade RSI extremes with the persistent position lifecycle from FMZ 442561.

    The Pine source enters long below the oversold level and short above the
    overbought level. Its explicit close predicates are unreachable because
    each requires the same RSI value to be on both sides of one threshold.
    Positions therefore persist through the neutral range and reverse when the
    opposite entry condition occurs. Pine's default pyramiding setting prevents
    repeated same-direction entries, and its default order size is one contract.

    The Nautilus RSI value is on a 0-1 scale while the levels are 0-100; the comparison
    is kept unchanged from the accepted port (owner decision), so at preset levels every
    completed bar reads as oversold and only long entries occur.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 1-unit quantity is a
    managed ``order_fraction`` of ``initial_capital x leverage`` sized through the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal first
    closes the open position reduce-only and opens the new side only from
    ``on_position_closed`` once flat with nothing pending (the former combined reversing
    order is gone). Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it (or a position without an average entry, e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat, with no entry on
    that path.
    """

    def __init__(
        self,
        config: SimpleCryptocurrencyTradingStrategyBasedOnRsiConfig,
    ) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.overbought_level > 100.0:
            raise ValueError("overbought_level must be no greater than 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._rsi.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._rsi.update_raw(bar.close.as_double())
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current = self._current_side()
        if self._exit_pending or (current != 0 and self._stop_required(current, bar)):
            if self._latch_exit(current != 0):
                return
        if not self._rsi.initialized or self._has_pending():
            return

        side = _entry_side(
            float(self._rsi.value),
            float(self.config.oversold_level),
            float(self.config.overbought_level),
        )
        if side is None or self._already_on_side(side):
            return
        self._submit_target(1 if side == OrderSide.BUY else -1, bar.close.as_double())

    def _already_on_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: int, price: float) -> None:
        """Move to a net target without pyramiding.

        An opposite position is closed reduce-only first; the new side opens only from
        ``on_position_closed`` once actually flat with no pending orders.
        """
        current_side = self._current_side()
        if target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._deferred_entry is not None or self._has_pending():
            return
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open(target, price)

    def _open(self, target: int, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None

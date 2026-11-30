from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-rsi-trend-momentum"


class DualMaRsiTrendMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_period: PositiveInt = 10
    long_ma_period: PositiveInt = 50
    rsi_period: PositiveInt = 14
    oversold_level: PositiveFloat = 30.0
    overbought_level: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.18


class DualMaRsiTrendMomentum(Strategy):
    """Trade the FMZ dual-SMA trend state with RSI entry and exit levels.

    The source evaluates the current SMA relationship on every completed
    five-minute bar. It enters long below the RSI oversold level while the
    short SMA is above the long SMA, and enters short for the inverse state.
    Opposite RSI extremes close the corresponding position. The source has no
    stop-loss or take-profit order beyond those RSI exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until a bar without that side's
    entry condition.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit, exit latch and same-side re-entry block after a stop.
    """

    def __init__(self, config: DualMaRsiTrendMomentumConfig) -> None:
        super().__init__(config)
        if config.short_ma_period >= config.long_ma_period:
            raise ValueError("short_ma_period must be less than long_ma_period")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.overbought_level > 100.0:
            raise ValueError("overbought_level must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = SimpleMovingAverage(int(config.short_ma_period))
        self._long_ma = SimpleMovingAverage(int(config.long_ma_period))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_signal = 0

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

        long_entry, short_entry, close_long, close_short = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        entry_signal = 1 if long_entry else -1 if short_entry else 0
        if self._blocked_signal:
            if entry_signal == self._blocked_signal:
                return
            self._blocked_signal = 0

        close = bar.close.as_double()
        # Pine strategy.entry reverses an opposite position before establishing the
        # requested side: close reduce-only first, open once actually flat.
        if long_entry and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
            return
        if short_entry and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)
            return
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        if self._has_pending():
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        self._rsi.update_raw(close)
        if not trade or not (
            self._short_ma.initialized and self._long_ma.initialized and self._rsi.initialized
        ):
            return False, False, False, False
        return self._evaluate_signals(
            short_ma=float(self._short_ma.value),
            long_ma=float(self._long_ma.value),
            rsi=float(self._rsi.value),
            oversold=float(self.config.oversold_level),
            overbought=float(self.config.overbought_level),
        )

    @staticmethod
    def _evaluate_signals(
        *,
        short_ma: float,
        long_ma: float,
        rsi: float,
        oversold: float,
        overbought: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Return long entry, short entry, long exit, and short exit flags."""
        return (
            short_ma > long_ma and rsi < oversold,
            short_ma < long_ma and rsi > overbought,
            rsi > overbought,
            rsi < oversold,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            ),
        )

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ma.reset()
        self._long_ma.reset()
        self._rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0

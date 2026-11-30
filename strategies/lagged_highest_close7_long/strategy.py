from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "lagged-highest-close7-long"


class LaggedHighestClose7LongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    highest_length: PositiveInt = 7
    short_lag: PositiveInt = 7
    long_lag: PositiveInt = 20
    partial_exit_fraction: PositiveFloat = 0.50
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class LaggedHighestClose7Long(Strategy):
    """Lagged highest-close cross long with partial loss trim and crossunder exit.

    FMZ index 3146 (Closing-Price-Comparison-Dual-Moving-Average-Crossover-Strategy.md).
    Executable Pine uses ``ta.highest(close, 7)[7]`` vs ``ta.highest(close, 7)[20]`` as
    regime filter; long on ``crossover(close, closingB7)`` when short lag is below long lag.
    While open, closes 50% on unrealized loss or when Pine's ``profit_take`` branch would
    fire (``current_profit < profit*0.95``, effectively dead on positive PnL). Exit on
    ``crossunder(close, closingB7)``. ``highB14`` plot and fixed-capital ``qty_find`` are
    omitted; ``order_fraction`` sizes entries. Bar TF: source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``. Narrative mentions SMA averages but Pine uses lagged
    ``highest(close,7)``.

    Changelog 2026-08-13: gate partial exits and crossunder flat inside
    ``closingB7 < closingB14`` to match Pine block scope.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 0.30 maps to ``order_fraction``
    0.30 at venue leverage 1); entries only from flat with no pending orders. Partial
    trims and the crossunder exit stay reduce-only on the actual position. The partial
    loss trim never fully exits, so an added ``stop_loss_pct`` loss exit (not in the
    source) closes the whole position reduce-only when a completed bar low breaches the
    percentage below the actual average entry price, in or out of the regime, then
    latches (cancel open orders, keep closing) until flat with nothing pending. A
    position without a strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: LaggedHighestClose7LongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.partial_exit_fraction <= 0.0 or config.partial_exit_fraction > 1.0:
            raise ValueError("partial_exit_fraction must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hl = int(config.highest_length)
        self._closes: deque[float] = deque(maxlen=hl)
        self._h7_history: deque[float] = deque(maxlen=int(config.long_lag) + 2)
        self._prev_close: float | None = None
        self._prev_closing_b7: float | None = None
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
            close = data.close.as_double()
            closing_b7, _ = self._update_levels(close)
            if closing_b7 is not None:
                self._prev_close = close
                self._prev_closing_b7 = closing_b7

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        closing_b7, closing_b14 = self._update_levels(close)
        if self._risk_exit(bar):
            return
        if closing_b7 is None or closing_b14 is None:
            return
        if self._has_pending():
            return

        prev_close = self._prev_close
        prev_b7 = self._prev_closing_b7
        cross_up = (
            prev_close is not None
            and prev_b7 is not None
            and prev_close <= prev_b7
            and close > closing_b7
        )
        cross_dn = (
            prev_close is not None
            and prev_b7 is not None
            and prev_close >= prev_b7
            and close < closing_b7
        )
        self._prev_close = close
        self._prev_closing_b7 = closing_b7

        regime = closing_b7 < closing_b14
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            if regime and cross_up:
                self._enter(close)
            return
        if not regime:
            return

        profit = self._open_profit(close)
        if profit is not None:
            if profit < 0.0:
                self._close_fraction(self.config.partial_exit_fraction, close)
            else:
                profit_take = profit * 0.95
                if profit < profit_take:
                    self._close_fraction(self.config.partial_exit_fraction, close)
        if cross_dn:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the stop and exit latch; True while an exit is in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Missing strategy position record or an unexpected short: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _update_levels(self, close: float) -> tuple[float | None, float | None]:
        self._closes.append(close)
        if len(self._closes) < int(self.config.highest_length):
            return None, None
        h7 = max(self._closes)
        self._h7_history.append(h7)
        short_idx = int(self.config.short_lag) + 1
        long_idx = int(self.config.long_lag) + 1
        if len(self._h7_history) < long_idx:
            return None, None
        closing_b7 = self._h7_history[-short_idx]
        closing_b14 = self._h7_history[-long_idx]
        return closing_b7, closing_b14

    def _open_profit(self, close: float) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        pos = positions[0]
        entry = float(pos.avg_px_open)
        qty = float(pos.quantity)
        mult = float(self.instrument.multiplier) if self.instrument else 1.0
        return (close - entry) * qty * mult

    def _close_fraction(self, fraction: float, price: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        if raw <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._h7_history.clear()
        self._prev_close = None
        self._prev_closing_b7 = None

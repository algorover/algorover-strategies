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


STRATEGY_SLUG = "gap-squeeze-trail-long"


class GapSqueezeTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    buy_pct: PositiveFloat = 3.0
    sell_pct: PositiveFloat = 1.0
    stop_pct: PositiveFloat = 1.0
    max_bars_to_exit: PositiveInt = 2
    use_max_bars: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GapSqueezeTrailLong(Strategy):
    """Long-only gap squeeze with trailing buy limit and percent brackets.

    FMZ index 3037 (Trailing-Stop-Loss-Strategy-Based-on-Price-Gaps.md). Pine binds
  ``buyLimitPrice = close * (1 - buyPct)`` while flat; fills on ``low <= limit``.
    In-trade ``strategy.exit`` uses avg entry for TP/SL; optional max-bars exit.
    Overview mentions rolling lows but executable Pine uses ``close`` as bind.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Long-only per
    ``strategy.risk.allow_entry_in(long)``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` of ``initial_capital`` x ``leverage``,
    replacing the source 100% equity). As in Pine ``strategy.exit``, the percent
    take-profit and stop are anchored to the actual average entry price (``avg_px_open``),
    so they are rebuilt from the position after a restart; a net position without a
    strategy position record is closed. Any exit (TP, stop, max-bars) latches: cancel open
    orders and keep closing reduce-only until flat with nothing pending; no entry on that
    path. After an exit, a new squeeze limit touch may re-enter once flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, brackets from avg_px_open
    and exit latch.
    """

    def __init__(self, config: GapSqueezeTrailLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_pct < 100:
            raise ValueError("stop_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bars_in_trade = 0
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
        pass

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        buy_ratio = float(self.config.buy_pct) / 100.0
        sell_ratio = float(self.config.sell_pct) / 100.0
        stop_ratio = float(self.config.stop_pct) / 100.0
        buy_limit = close * (1.0 - buy_ratio)

        if is_long:
            self._bars_in_trade += 1
            entry = self._position_entry()
            if entry <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._clear_trade()
                self._latch_exit(True)
                return
            self._entry_price = entry
            self._take_profit_price = entry * (1.0 + sell_ratio)
            self._stop_price = entry * (1.0 - stop_ratio)
            tp_hit = high * 100.0 >= entry * (100.0 + float(self.config.sell_pct))
            sl_hit = low * 100.0 <= entry * (100.0 - float(self.config.stop_pct))
            max_bars_hit = (
                self.config.use_max_bars
                and self._bars_in_trade >= int(self.config.max_bars_to_exit)
            )
            if tp_hit or sl_hit or max_bars_hit:
                self._clear_trade()
                self._latch_exit(True)
            return

        if low <= buy_limit:
            self._enter(OrderSide.BUY, buy_limit)
            self._entry_price = buy_limit
            self._take_profit_price = buy_limit * (1.0 + sell_ratio)
            self._stop_price = buy_limit * (1.0 - stop_ratio)
            self._bars_in_trade = 0

    def _position_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else 0.0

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

    def _clear_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bars_in_trade = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._clear_trade()

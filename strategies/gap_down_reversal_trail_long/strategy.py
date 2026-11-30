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


STRATEGY_SLUG = "gap-down-reversal-trail-long"


class GapDownReversalTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trail_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class GapDownReversalTrailLong(Strategy):
    """Gap-down bullish-reversal long with ratcheting percent trail stop.

    FMZ index 5492 (跳空缺口反转策略Gap-Down-Reversal-Strategy.md). Executable Pine:
    ``gap_d_r = open < close[1] and close > open`` enters long; trailing stop ratchets
    at ``close * (1 - trail_pct)``. Long-only. Source backtest header ``period: 1m``
    but gap logic is daily → ``1-DAY-LAST-EXTERNAL`` (Binance daily gap semantics).
    ``afterStartDate`` gate omitted (inactive on perpetual backtest window).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` of ``initial_capital`` x ``leverage``).
    The source ratcheting trail is the loss exit: it starts at ``close * (1 - trail_pct)``
    on the entry bar and only moves up. When a position has no recorded trail level (e.g.
    after a restart) the level is rebuilt from the actual average entry price; a net
    position without a strategy position record is closed. A trail hit latches the exit
    (cancel open orders, keep closing reduce-only) until flat with nothing pending; no
    entry is made on that path. A later gap-down reversal may re-enter once flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, trail rebuild from
    avg_px_open after restart and exit latch.
    """

    def __init__(self, config: GapDownReversalTrailLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.trail_loss_pct < 1.0:
            raise ValueError("trail_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
        self._trail_stop = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = False
        if trade:
            is_long = self.portfolio.is_net_long(trade_id)
        trail_pct = float(self.config.trail_loss_pct)
        ready = self._prev_close is not None

        if trade and (self._exit_pending or (is_long and self._trail_hit(low))):
            self._trail_stop = 0.0
            if self._latch_exit(is_long):
                self._prev_close = close
                return ready
            is_long = False

        if trade and is_long:
            stop_value = close * (1.0 - trail_pct)
            self._trail_stop = max(stop_value, self._trail_stop)

        if trade and ready and not self._has_pending():
            gap_d_r = open_ < self._prev_close and close > open_
            if gap_d_r and not is_long:
                self._enter(close)
                self._trail_stop = close * (1.0 - trail_pct)

        self._prev_close = close
        return ready

    def _trail_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._trail_stop <= 0.0:
            # No recorded trail (restart): rebuild the level from the actual average entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._trail_stop = entry * (1.0 - float(self.config.trail_loss_pct))
        return low <= self._trail_stop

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
        self._prev_close = None
        self._trail_stop = 0.0

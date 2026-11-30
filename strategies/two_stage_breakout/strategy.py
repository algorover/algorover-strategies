from __future__ import annotations

from datetime import datetime, timezone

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


STRATEGY_SLUG = "two-stage-breakout"


class TwoStageBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pips: PositiveInt = 200
    take_profit_pips: PositiveInt = 400
    trigger_percentage_1: PositiveFloat = 0.25
    trigger_percentage_2: PositiveFloat = 0.35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TwoStageBreakout(Strategy):
    """Contrarian breakout strategy anchored to each day's 02:00 bar open.

    FMZ strategy 430872 enters short after a positive threshold break and long
    after a negative threshold break. Its second-stage entries have the same
    side as the existing position. Pine's default pyramiding limit therefore
    makes those entries state-preserving no-ops while an existing position is
    open. The stage-two signal is retained explicitly by ``_signals``.

    Managed runtime (Strategy Refactor V3): every opening is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy ``notional_fraction`` 0.30 of
    the account balance) against the Runtime exposure snapshot. A reversal closes the old
    side reduce-only first and opens the new side on a later bar only when flat with no
    pending orders. A bracket hit closes through a persistent exit latch (cancel orders,
    reduce-only close until flat with nothing pending). After a restart the pip brackets
    are rebuilt from the actual average fill; a position without an average price is
    latch-closed.
    """

    def __init__(self, config: TwoStageBreakoutConfig) -> None:
        super().__init__(config)
        if config.trigger_percentage_2 < config.trigger_percentage_1:
            raise ValueError("trigger_percentage_2 must be >= trigger_percentage_1")
        if config.stop_loss_pips < 1 or config.take_profit_pips < 1:
            raise ValueError("stop_loss_pips and take_profit_pips must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._anchor_open: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_reversal: OrderSide | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        open_price = bar.open.as_double()
        close = bar.close.as_double()
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if timestamp.hour == 2 and timestamp.minute == 0:
            self._anchor_open = open_price
        if self._exit_pending and self._latch_exit():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._stop_price <= 0.0 and not self._restore_brackets(is_long):
            self._latch_exit()  # untracked position: fail closed
            return
        if (is_long or is_short) and self._bracket_hit(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        ):
            self._pending_reversal = None
            self._latch_exit()
            return
        if self._anchor_open is None:
            return

        position_side = OrderSide.BUY if is_long else OrderSide.SELL if is_short else None
        percentage_change = (close - self._anchor_open) / self._anchor_open * 100.0
        entry_side, stage_two_side = self._signals(percentage_change, position_side)

        # A same-side stage-two entry is intentionally suppressed by the
        # source strategy's default pyramiding limit of zero.
        if stage_two_side == position_side:
            stage_two_side = None

        if self._has_pending():
            return
        if position_side is not None and entry_side is not None and entry_side != position_side:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            self._pending_reversal = entry_side
            return
        if position_side is not None:
            return

        side = self._pending_reversal or entry_side or stage_two_side
        self._pending_reversal = None
        if side is None:
            return
        if self._enter(side, close):
            self._set_brackets(entry=close, side=side)

    def _restore_brackets(self, is_long: bool) -> bool:
        """Rebuild the pip brackets of a restarted position from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return False
        self._set_brackets(entry=average, side=OrderSide.BUY if is_long else OrderSide.SELL)
        return True

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _signals(
        self,
        percentage_change: float,
        position_side: OrderSide | None,
    ) -> tuple[OrderSide | None, OrderSide | None]:
        """Return ``(primary_entry, same-side_stage_two_entry)`` signals."""
        primary = None
        if percentage_change >= float(self.config.trigger_percentage_1):
            primary = OrderSide.SELL
        elif percentage_change <= -float(self.config.trigger_percentage_1):
            primary = OrderSide.BUY

        stage_two = None
        if position_side == OrderSide.SELL and percentage_change <= -float(
            self.config.trigger_percentage_2
        ):
            stage_two = OrderSide.SELL
        elif position_side == OrderSide.BUY and percentage_change >= float(
            self.config.trigger_percentage_2
        ):
            stage_two = OrderSide.BUY
        return primary, stage_two

    def _set_brackets(self, *, entry: float, side: OrderSide) -> None:
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        self._stop_price, self._take_profit_price = self._bracket_prices(
            entry=entry,
            tick_size=tick_size,
            stop_loss_pips=int(self.config.stop_loss_pips),
            take_profit_pips=int(self.config.take_profit_pips),
            side=side,
        )

    @staticmethod
    def _bracket_prices(
        *,
        entry: float,
        tick_size: float,
        stop_loss_pips: int,
        take_profit_pips: int,
        side: OrderSide,
    ) -> tuple[float, float]:
        """Return ``(stop_price, take_profit_price)`` in instrument ticks."""
        stop_distance = tick_size * stop_loss_pips
        profit_distance = tick_size * take_profit_pips
        if side == OrderSide.BUY:
            return entry - stop_distance, entry + profit_distance
        return entry + stop_distance, entry - profit_distance

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if self._stop_price < self._take_profit_price:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._anchor_open = None
        self._pending_reversal = None
        self._exit_pending = False
        self._clear_brackets()

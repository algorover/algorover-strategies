from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "prior-day-high-gap-bracket-long"


class PriorDayHighGapBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    gap_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 9.0
    trail_activate_pct: PositiveFloat = 2.0
    trail_offset_pct: PositiveFloat = 1.0
    use_trailing_stop: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PriorDayHighGapBracketLong(Strategy):
    """Prior trading-day high breakout with gap stop entry and percent brackets.

    FMZ index 5513 (追踪昨日高点策略Yesterdays-High-Breakout-Trend-Following-
    Strategy.md). Executable Pine: buy stop at prior session high plus gap while
    close remains below that high; percent stop-loss/take-profit from average
    entry with optional trailing stop (ROC/EMA close filters left at defaults).
    Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL`` plus daily prior high.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Bracket exits (stop_loss_pct from the entry trigger, take
    profit and trail) cancel open orders and close reduce-only through a persistent latch
    until the position is actually flat with nothing pending. After a restart an open
    position without recorded brackets rebuilds them from the position ``avg_px_open``;
    a net position without a strategy position record is latch-closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    Changelog: 2026-08-21 — entry reference uses the latest completed daily high
    (``_last_daily_high``), not a two-day-lagged ``_prior_day_high``.
    """

    def __init__(self, config: PriorDayHighGapBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._last_daily_high: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._trail_stop = 0.0
        self._high_water = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._on_daily_bar(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._on_daily_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)

        exit_now = self._exit_pending
        if in_position and not exit_now:
            if not is_long or not self._restore_brackets():
                exit_now = True
            else:
                self._update_trail(high, close)
                exit_now = self._bracket_hit(high, low)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = False

        if self._has_pending():
            return

        if is_long:
            return

        ref_high = self._last_daily_high
        if ref_high is None or ref_high <= 0.0:
            return
        if close >= ref_high:
            return

        entry_stop = ref_high * (1.0 + float(self.config.gap_pct) / 100.0)
        if high >= entry_stop:
            self._enter(entry_stop)

    def _restore_brackets(self) -> bool:
        """Rebuild missing brackets from the actual average entry; False when impossible."""
        if self._entry_price > 0.0 and self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return False
        self._set_brackets(avg)
        return True

    def _set_brackets(self, entry: float) -> None:
        self._entry_price = entry
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        self._high_water = entry
        self._trail_active = False
        self._trail_stop = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _on_daily_bar(self, bar: Bar) -> None:
        self._last_daily_high = bar.high.as_double()

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        _ = (bar, trade)

    def _update_trail(self, high: float, close: float) -> None:
        if self._entry_price <= 0.0:
            return
        self._high_water = max(self._high_water, high)
        if not self.config.use_trailing_stop:
            return
        activate = self._entry_price * (1.0 + float(self.config.trail_activate_pct) / 100.0)
        if not self._trail_active and self._high_water >= activate:
            self._trail_active = True
        if self._trail_active:
            offset = close * float(self.config.trail_offset_pct) / 100.0
            self._trail_stop = max(self._trail_stop, self._high_water - offset)

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._stop_price > 0.0 and low <= self._stop_price:
            return True
        if self._take_profit_price > 0.0 and high >= self._take_profit_price:
            return True
        if self._trail_active and self._trail_stop > 0.0 and low <= self._trail_stop:
            return True
        return False

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._trail_stop = 0.0
        self._high_water = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(price)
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._last_daily_high = None
        self._exit_pending = False
        self._reset_brackets()

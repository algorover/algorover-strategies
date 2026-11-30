from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "seed-bar-pct-breakout-bracket"


class SeedBarPctBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_candles: PositiveInt = 5
    percentage_up: PositiveFloat = 0.09
    percentage_down: PositiveFloat = 0.09
    target_pct: PositiveFloat = 0.45
    stop_loss_pct: PositiveFloat = 0.18
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SeedBarPctBreakoutBracket(Strategy):
    """Seed-bar high/low breakout with percent brackets and one-trade lock.

    FMZ index 3727 (Enhanced-Breakout-Strategy-with-Targets-and-Stop-Loss-Optimization.md).
    Pine: track high/low of first ``initial_candles`` bars, add/subtract percent offsets,
    enter on close breakout; ``strategy.exit`` at entry ``±`` target/stop percent;
    ``breakout_occurred`` resets when flat. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``. Seed bars count only live ``on_bar`` bars (not
    ``request_bars`` warmup) so bar_index 0..N-1 matches Pine.
    Changelog 2026-08-17: skip warmup in seed tracking (REAL_BUG).
    Changelog 2026-09-26: Strategy Refactor V3. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot; entries are taken
    only when flat (the one-trade lock already prevents in-position reversals). A bracket
    hit cancels open orders and latches reduce-only closes until flat with nothing pending,
    so there is no same-bar re-entry on that path. After a restart the bracket is rebuilt
    from the actual average entry price, or the position is closed when there is no
    strategy position record.
    """

    def __init__(self, config: SeedBarPctBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_count = 0
        self._highest_high: float | None = None
        self._lowest_low: float | None = None
        self._upper_level: float | None = None
        self._lower_level: float | None = None
        self._breakout_occurred = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = is_long = is_short = False
        if self._has_pending():
            return

        state = self._advance(bar, trade=True)
        if state is None:
            return

        close, high, low, upper, lower = state

        if not in_position:
            self._breakout_occurred = False
        else:
            if self._stop_price <= 0.0 and not self._rebuild_brackets(is_long):
                self._latch_exit(True)
                return
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._breakout_occurred = False
                self._latch_exit(True)
                return
            return

        if upper is None or lower is None:
            return

        long_cond = not self._breakout_occurred and close > upper
        short_cond = not self._breakout_occurred and close < lower
        target = float(self.config.target_pct) / 100.0
        stop = float(self.config.stop_loss_pct) / 100.0

        if long_cond:
            self._enter(OrderSide.BUY, close)
            entry = self._avg_entry() or close
            self._take_profit_price = entry * (1.0 + target)
            self._stop_price = entry * (1.0 - stop)
            self._breakout_occurred = True
        elif short_cond:
            self._enter(OrderSide.SELL, close)
            entry = self._avg_entry() or close
            self._take_profit_price = entry * (1.0 - target)
            self._stop_price = entry * (1.0 + stop)
            self._breakout_occurred = True

    def _rebuild_brackets(self, is_long: bool) -> bool:
        """Restart recovery: re-arm the bracket from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        entry = float(positions[0].avg_px_open)
        target = float(self.config.target_pct) / 100.0
        stop = float(self.config.stop_loss_pct) / 100.0
        self._take_profit_price = entry * (1.0 + target) if is_long else entry * (1.0 - target)
        self._stop_price = entry * (1.0 - stop) if is_long else entry * (1.0 + stop)
        self._breakout_occurred = True
        return True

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, float | None, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        init = int(self.config.initial_candles)

        if self._bar_count < init:
            self._highest_high = high if self._highest_high is None else max(self._highest_high, high)
            self._lowest_low = low if self._lowest_low is None else min(self._lowest_low, low)
            self._bar_count += 1
            if not trade:
                return None
            if self._bar_count < init:
                return None

        if self._highest_high is not None and self._lowest_low is not None:
            up = float(self.config.percentage_up) / 100.0
            down = float(self.config.percentage_down) / 100.0
            self._upper_level = self._highest_high * (1.0 + up)
            self._lower_level = self._lowest_low * (1.0 - down)

        if not trade:
            return None
        return close, high, low, self._upper_level, self._lower_level

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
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
        self._bar_count = 0
        self._highest_high = None
        self._lowest_low = None
        self._upper_level = None
        self._lower_level = None
        self._breakout_occurred = False
        self._clear_brackets()
        self._exit_pending = False

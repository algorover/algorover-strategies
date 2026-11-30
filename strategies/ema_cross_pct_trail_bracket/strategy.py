from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-cross-pct-trail-bracket"


class EmaCrossPctTrailBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 20
    slow_len: PositiveInt = 50
    initial_profit_pct: PositiveFloat = 1.0
    initial_sl_pct: PositiveFloat = 1.0
    initiate_trailing_pct: PositiveFloat = 0.5
    trail_profit_pct: PositiveFloat = 0.3
    trail_sl_pct: PositiveFloat = 0.3
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossPctTrailBracket(Strategy):
    """EMA golden/dead cross entries with percent trailing target and stop brackets.

    FMZ index 5466 (跟踪止损移动均线交易策略Tracking-Stop-Loss-Moving-Average-
    Trading-Strategy.md). Enter long/short on EMA cross when flat; initial 1% TP/SL;
    after 0.5% favorable move, trail target/SL by configured percents each step.
    Pine ``process_orders_on_close`` honored on bar close. Entries only when flat at
    bar open (``strategy.position_size == 0``), not same bar as bracket exit.
    Review 2026-08-21: gate entries on bar-start flat. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The initial percent stop fixed at the entry signal close
    (then trailed) is the loss exit. A position without recorded trade state (restart or
    external) is re-bracketed from the actual ``avg_px_open`` with the initial target and
    stop, or closed when no position record exists. Exits latch (cancel open orders, keep
    closing) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart re-bracketing,
    exit latch.
    """

    def __init__(self, config: EmaCrossPctTrailBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("initial_sl_pct", "trail_sl_pct"):
            if not 0.01 <= getattr(config, name) < 100:
                raise ValueError(f"{name} must be at least 0.01 and below 100")
        for name in ("initial_profit_pct", "initiate_trailing_pct", "trail_profit_pct"):
            if getattr(config, name) >= 100:
                raise ValueError(f"{name} must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_len))
        self._slow = ExponentialMovingAverage(int(config.slow_len))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._side: str | None = None
        self._entry_price = 0.0
        self._target = 0.0
        self._stop_price = 0.0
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
        trade_id = self.config.instrument_id
        flat_at_open = self.portfolio.is_flat(trade_id)
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            self._clear_trade()
            in_position = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if in_position:
            side = "long" if is_long else "short"
            if self._side != side and not self._rebuild_trade(side):
                # Net position without a position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            if self._exit_hit(close):
                self._latch_exit(True)
            return
        self._clear_trade()

        if signals is None or not flat_at_open:
            return
        if signals["go_long"]:
            if self._enter(OrderSide.BUY, close):
                self._open_long(close)
        elif signals["go_short"]:
            if self._enter(OrderSide.SELL, close):
                self._open_short(close)

    def _exit_hit(self, close: float) -> bool:
        if self._side == "long":
            self._maybe_trail_long(close)
            return close <= self._stop_price or close >= self._target
        self._maybe_trail_short(close)
        return close >= self._stop_price or close <= self._target

    def _rebuild_trade(self, side: str) -> bool:
        """Re-bracket a restarted/external position from its actual average entry."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            return False
        if side == "long":
            self._open_long(entry)
        else:
            self._open_short(entry)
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

    def _profit_frac(self) -> float:
        return float(self.config.initial_profit_pct) / 100.0

    def _sl_frac(self) -> float:
        return float(self.config.initial_sl_pct) / 100.0

    def _trail_start_frac(self) -> float:
        return float(self.config.initiate_trailing_pct) / 100.0

    def _trail_profit_frac(self) -> float:
        return float(self.config.trail_profit_pct) / 100.0

    def _trail_sl_frac(self) -> float:
        return float(self.config.trail_sl_pct) / 100.0

    def _open_long(self, close: float) -> None:
        self._side = "long"
        self._entry_price = close
        self._target = close * (1.0 + self._profit_frac())
        self._stop_price = close * (1.0 - self._sl_frac())

    def _open_short(self, close: float) -> None:
        self._side = "short"
        self._entry_price = close
        self._target = close * (1.0 - self._profit_frac())
        self._stop_price = close * (1.0 + self._sl_frac())

    def _maybe_trail_long(self, close: float) -> bool:
        trigger = close >= self._entry_price * (1.0 + self._trail_start_frac())
        if not trigger:
            return False
        self._target += self._target * self._trail_profit_frac()
        self._stop_price += self._stop_price * self._trail_sl_frac()
        self._entry_price += self._entry_price * self._trail_start_frac()
        return True

    def _maybe_trail_short(self, close: float) -> bool:
        trigger = close <= self._entry_price * (1.0 - self._trail_start_frac())
        if not trigger:
            return False
        self._target -= self._target * self._trail_profit_frac()
        self._stop_price -= self._stop_price * self._trail_sl_frac()
        self._entry_price -= self._entry_price * self._trail_start_frac()
        return True

    def _clear_trade(self) -> None:
        self._side = None
        self._entry_price = 0.0
        self._target = 0.0
        self._stop_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._prev_fast = fast
        self._prev_slow = slow
        if prev_fast is None or prev_slow is None or not trade:
            return None

        go_long = _crossed_over(prev_fast, prev_slow, fast, slow)
        go_short = _crossed_under(prev_fast, prev_slow, fast, slow)
        return {"go_long": go_long, "go_short": go_short}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_trade()
        self._exit_pending = False

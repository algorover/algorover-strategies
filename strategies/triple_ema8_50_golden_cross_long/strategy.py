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


STRATEGY_SLUG = "triple-ema8-50-golden-cross-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TripleEma850GoldenCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 8
    mid_ema_length: PositiveInt = 50
    slow_ema_length: PositiveInt = 200
    profit_ema_length: PositiveInt = 50
    require_above_slow: bool = False
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleEma850GoldenCrossLong(Strategy):
    """Triple EMA golden cross long with close profit exit.

    FMZ index 5595 (Long-Only-Triple-EMA-Golden-Cross-Trading-Strategy.md).
    Long on ``crossover(ema8, ema50)``; optional ``ema8 > ema200`` filter;
    close on ``crossunder(close, ema50 profit)``. Long-only. Source ``period: 5m``
    → ``5-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The profit-EMA exit is a close-relative indicator exit, so V3 adds a ``stop_loss_pct``
    backstop (not in the source): a completed bar low at the percentage below the actual
    average entry (``avg_px_open``) closes reduce-only and latches (cancel open orders,
    keep closing) until flat with nothing pending. A position without a strategy record,
    or an unexpected short, is closed the same way. An exit bar no longer re-enters on the
    same bar; a new entry waits for a later golden cross.
    """

    def __init__(self, config: TripleEma850GoldenCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_mid = ExponentialMovingAverage(int(config.mid_ema_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._ema_profit = ExponentialMovingAverage(int(config.profit_ema_length))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_mid: float | None = None
        self._prev_profit: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        enter_long, exit_long = signals["entry"], signals["exit"]
        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, close: float, *, trade: bool) -> dict[str, bool] | None:
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        prev_mid = self._prev_mid
        prev_profit = self._prev_profit
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        self._ema_profit.update_raw(close)
        if not all(
            x.initialized
            for x in (self._ema_fast, self._ema_mid, self._ema_slow, self._ema_profit)
        ):
            self._store_prev(close)
            return None
        fast = float(self._ema_fast.value)
        mid = float(self._ema_mid.value)
        slow = float(self._ema_slow.value)
        profit = float(self._ema_profit.value)
        entry = exit_sig = False
        if trade and prev_fast is not None and prev_mid is not None and prev_close is not None:
            golden = _crossed_over(prev_fast, prev_mid, fast, mid)
            if self.config.require_above_slow:
                golden = golden and fast > slow
            exit_sig = (
                prev_close is not None
                and prev_profit is not None
                and _crossed_under(prev_close, prev_profit, close, profit)
            )
            entry = golden
        self._prev_close = close
        self._prev_fast = fast
        self._prev_mid = mid
        self._prev_profit = profit
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _store_prev(self, close: float) -> None:
        if self._ema_fast.initialized:
            self._prev_fast = float(self._ema_fast.value)
        if self._ema_mid.initialized:
            self._prev_mid = float(self._ema_mid.value)
        if self._ema_profit.initialized:
            self._prev_profit = float(self._ema_profit.value)
        self._prev_close = close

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._ema_profit.reset()
        self._prev_close = None
        self._prev_fast = None
        self._prev_mid = None
        self._prev_profit = None
        self._exit_pending = False

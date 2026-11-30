from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "ema-stack-pullback-trend-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaStackPullbackTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 8
    ema_mid_length: PositiveInt = 12
    ema_slow_length: PositiveInt = 24
    ema_trend_length: PositiveInt = 72
    profit_target_ticks: PositiveInt = 100
    trailing_stop_ticks: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackPullbackTrendLong(Strategy):
    """Multi-EMA pullback and trend long with tick bracket exits.

    FMZ index 5493 (轨迹追踪指数移动均线策略Trend-Following-Exponential-Moving-Average-Strategy.md).
    Executable Pine long-only: pullback when close crosses ema12/24/72 together; trend
    when close crosses ema72 with ema8 crossing ema12/24. Pullback uses tick TP/trail;
    initial entry exits on ema12 crossunder ema24. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: update EMAs before crossover checks; refresh pullback take-profit
    each bar at ``close + profit_ticks * tick`` per Pine ``strategy.exit`` refresh.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Initial (trend) entries have no source loss exit and the
    pullback tick trail is lost on restart, so an added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price. Every exit latches (cancel open orders, keep closing
    reduce-only) until actually flat with nothing pending; indicators keep updating while
    the latch is active but no entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: EmaStackPullbackTrendLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema8 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema12 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema24 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._ema72 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._prev_close: float | None = None
        self._prev_ema8: float | None = None
        self._prev_ema12: float | None = None
        self._prev_ema24: float | None = None
        self._prev_ema72: float | None = None
        self._entry_kind: str | None = None
        self._entry_price = 0.0
        self._trail_stop = 0.0
        self._take_profit = 0.0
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            # Keep indicators current; no source exits or entries while the latch runs.
            self._advance(bar, trade=False)
            self._latch_exit(is_long)
            return
        self._advance(bar, trade=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_entry()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _tick(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = False
        if trade:
            is_long = self.portfolio.is_net_long(trade_id)
        tick = self._tick() if self.instrument is not None else 0.1
        profit_ticks = int(self.config.profit_target_ticks)
        trail_ticks = int(self.config.trailing_stop_ticks)
        prev_close = self._prev_close
        prev_ema8 = self._prev_ema8
        prev_ema12 = self._prev_ema12
        prev_ema24 = self._prev_ema24
        prev_ema72 = self._prev_ema72

        self._ema8.update_raw(close)
        self._ema12.update_raw(close)
        self._ema24.update_raw(close)
        self._ema72.update_raw(close)

        ready = (
            self._ema8.initialized
            and self._ema12.initialized
            and self._ema24.initialized
            and self._ema72.initialized
            and prev_close is not None
            and prev_ema8 is not None
            and prev_ema12 is not None
            and prev_ema24 is not None
            and prev_ema72 is not None
        )
        ema8 = float(self._ema8.value)
        ema12 = float(self._ema12.value)
        ema24 = float(self._ema24.value)
        ema72 = float(self._ema72.value)

        if trade and is_long and self._entry_kind == "pullback":
            self._take_profit = close + profit_ticks * tick
            stop_value = close - trail_ticks * tick
            self._trail_stop = max(self._trail_stop, stop_value)
            if high >= self._take_profit or low <= self._trail_stop:
                self._latch_exit(True)
                is_long = False

        if trade and ready and is_long and self._entry_kind == "initial":
            if _crossed_under(prev_ema12, prev_ema24, ema12, ema24):
                self._latch_exit(True)
                is_long = False

        if (
            trade
            and ready
            and not self._exit_pending
            and not self._has_pending()
            and not is_long
            and self._is_flat()
        ):
            pullback = (
                _crossed_over(prev_close, prev_ema12, close, ema12)
                and _crossed_over(prev_close, prev_ema24, close, ema24)
                and _crossed_over(prev_close, prev_ema72, close, ema72)
            )
            initial = (
                _crossed_over(prev_close, prev_ema72, close, ema72)
                and _crossed_over(prev_ema8, prev_ema12, ema8, ema12)
                and _crossed_over(prev_ema8, prev_ema24, ema8, ema24)
            )
            if pullback:
                self._enter(close, kind="pullback", profit_ticks=profit_ticks, trail_ticks=trail_ticks, tick=tick)
            elif initial:
                self._enter(close, kind="initial", profit_ticks=profit_ticks, trail_ticks=trail_ticks, tick=tick)

        if self._ema8.initialized:
            self._prev_ema8 = ema8
            self._prev_ema12 = ema12
            self._prev_ema24 = ema24
            self._prev_ema72 = ema72
        self._prev_close = close
        return ready

    def _enter(
        self,
        price: float,
        *,
        kind: str,
        profit_ticks: int,
        trail_ticks: int,
        tick: float,
    ) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_kind = kind
        self._entry_price = price
        if kind == "pullback":
            self._take_profit = price + profit_ticks * tick
            self._trail_stop = price - trail_ticks * tick

    def _clear_entry(self) -> None:
        self._entry_kind = None
        self._entry_price = 0.0
        self._trail_stop = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._ema8.reset()
        self._ema12.reset()
        self._ema24.reset()
        self._ema72.reset()
        self._prev_close = None
        self._prev_ema8 = None
        self._prev_ema12 = None
        self._prev_ema24 = None
        self._prev_ema72 = None
        self._clear_entry()
        self._exit_pending = False

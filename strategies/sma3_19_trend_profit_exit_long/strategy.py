from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma3-19-trend-profit-exit-long"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction * config.max_pyramid_legs > config.max_total_exposure_fraction:
        raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class Sma319TrendProfitExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 3
    long_length: PositiveInt = 19
    trend_length: PositiveInt = 100
    use_trend_filter: bool = True
    min_profit_pct: PositiveFloat = 3.0
    max_pyramid_legs: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.003
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class Sma319TrendProfitExitLong(Strategy):
    """SMA(3)/SMA(19) golden cross long with rising SMA(100) filter and profit exit.

    FMZ index 5792 (Golden-Cross-Trend-Following-Strategy.md). Executable Pine enters
    long on ``ta.crossover(short_ma, long_ma)`` when ``trend_ma > trend_ma[1]`` (or
    filter disabled). ``strategy.close_all`` only on ``crossunder`` when
    ``close > position_avg_price * (1 + min_profit_pct%)``. No short leg in source.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; ``process_orders_on_close`` honored.
    2026-08-21 review: profit exit uses ``position_avg_price``; ``pyramiding=100``
    capped via ``max_pyramid_legs``. 2026-08-21 sizing: each pyramid leg uses
    ``notional fraction / max_pyramid_legs`` so full stack stays within budget
    (Pine default qty=1 per leg, not 30% equity per leg).

    Strategy Refactor V3 (2026-09-26): every pyramid leg is one managed capital-fraction
    decision of ``order_fraction`` (the former 0.30 / 100 per-leg budget, 0.003) with the
    Runtime exposure snapshot, so filled legs and reserved opening orders count against
    the current-equity cap; at most ``max_pyramid_legs`` legs (source ``pyramiding=100``)
    and ``order_fraction x max_pyramid_legs <= max_total_exposure_fraction`` is validated.
    The added ``stop_loss_pct`` loss exit (not in the source) closes the whole stack
    reduce-only when a completed bar low breaches the percentage below the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.
    """

    def __init__(self, config: Sma319TrendProfitExitLongConfig) -> None:
        super().__init__(config)
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = SimpleMovingAverage(int(config.short_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        self._trend = SimpleMovingAverage(int(config.trend_length))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._prev_trend: float | None = None
        self._long_legs = 0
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        long_sig, exit_sig = self._advance(close, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if exit_sig and is_long and self._profit_exit_ok(close):
            self.close_all_positions(trade_id, reduce_only=True)
            self._long_legs = 0
            is_long = False
        if self._has_pending():
            return
        if long_sig and self._long_legs < int(self.config.max_pyramid_legs):
            if self._enter(close):
                self._long_legs += 1

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        prev_short = self._prev_short
        prev_long = self._prev_long
        prev_trend = self._prev_trend
        self._short.update_raw(close)
        self._long.update_raw(close)
        self._trend.update_raw(close)
        long_sig = exit_sig = False
        if (
            trade
            and self._short.initialized
            and self._long.initialized
            and self._trend.initialized
            and prev_short is not None
            and prev_long is not None
            and prev_trend is not None
        ):
            short_val = float(self._short.value)
            long_val = float(self._long.value)
            trend_val = float(self._trend.value)
            up_trend = trend_val > prev_trend
            in_trend = (not self.config.use_trend_filter) or up_trend
            cross_up = prev_short <= prev_long and short_val > long_val
            cross_down = prev_short >= prev_long and short_val < long_val
            if cross_up and in_trend:
                long_sig = True
            if cross_down:
                exit_sig = True
        if self._short.initialized and self._long.initialized and self._trend.initialized:
            self._prev_short = float(self._short.value)
            self._prev_long = float(self._long.value)
            self._prev_trend = float(self._trend.value)
        return long_sig, exit_sig

    def _profit_exit_ok(self, close: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        threshold = avg * (1.0 + float(self.config.min_profit_pct) / 100.0)
        return close > threshold

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on that path.
        """
        self._exit_pending = True
        self._long_legs = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self._exit_pending = False
        self._short.reset()
        self._long.reset()
        self._trend.reset()
        self._prev_short = None
        self._prev_long = None
        self._prev_trend = None
        self._long_legs = 0

from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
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

STRATEGY_SLUG = "ema-stack-rsi60-filter-long"


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaStackRsi60FilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_mid_length: PositiveInt = 21
    ema_slow_length: PositiveInt = 63
    ema_trend_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_entry_max: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackRsi60FilterLong(Strategy):
    """Four-EMA bullish stack with RSI cap entry and EMA cross exit.

    FMZ index 4258 (多重指数移动平均线趋势确认与RSI过滤入场策略-Multiple-
    EMA-Trend-Confirmation-with-RSI-Entry-Filter-Strategy.md). Long when
    EMA9>EMA21>EMA63>EMA200, close>EMA9, and RSI(14)<=60; exit on
    ``crossunder(ema21, ema63)``. Commented RSI>80 / EMA126 exits omitted.
    Background colors are plot-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine 10% equity sizing → legacy ``notional_fraction`` 0.3,
    now managed ``order_fraction`` 0.3 at leverage 1.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source has no loss exit, so an added ``stop_loss_pct``
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry price. Every exit latches (cancel open orders, keep closing reduce-only) until
    actually flat with nothing pending. The stop is derived from the cached position on
    every bar, so it also protects a position found after a restart.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: EmaStackRsi60FilterLongConfig) -> None:
        super().__init__(config)
        if not (
            config.ema_fast_length
            < config.ema_mid_length
            < config.ema_slow_length
            < config.ema_trend_length
        ):
            raise ValueError("EMA lengths must be strictly increasing")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema9 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema21 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema63 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._prev_ema21: float | None = None
        self._prev_ema63: float | None = None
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
        signals = self._advance(bar.close.as_double(), trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        entry_sig, exit_sig = signals
        close = bar.close.as_double()
        if is_long and exit_sig:
            self._latch_exit(True)
        elif entry_sig and not is_long and self._is_flat():
            self._enter(OrderSide.BUY, close)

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

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool] | None:
        prev_ema21 = self._prev_ema21
        prev_ema63 = self._prev_ema63
        self._ema9.update_raw(close)
        self._ema21.update_raw(close)
        self._ema63.update_raw(close)
        self._ema200.update_raw(close)
        self._rsi.update_raw(close)
        if not (
            self._ema9.initialized
            and self._ema21.initialized
            and self._ema63.initialized
            and self._ema200.initialized
            and self._rsi.initialized
        ):
            if self._ema21.initialized and self._ema63.initialized:
                self._prev_ema21 = float(self._ema21.value)
                self._prev_ema63 = float(self._ema63.value)
            return None

        e9 = float(self._ema9.value)
        e21 = float(self._ema21.value)
        e63 = float(self._ema63.value)
        e200 = float(self._ema200.value)
        rsi = float(self._rsi.value)
        bullish = e9 > e21 > e63 > e200
        entry_sig = bullish and close > e9 and rsi <= float(self.config.rsi_entry_max)
        exit_sig = False
        if prev_ema21 is not None and prev_ema63 is not None:
            exit_sig = _crossed_under(prev_ema21, prev_ema63, e21, e63)
        self._prev_ema21 = e21
        self._prev_ema63 = e63
        if not trade:
            return None
        return entry_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._ema9.reset()
        self._ema21.reset()
        self._ema63.reset()
        self._ema200.reset()
        self._rsi.reset()
        self._prev_ema21 = None
        self._prev_ema63 = None
        self._exit_pending = False

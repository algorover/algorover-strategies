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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "macd-weekly-gate-daily-cross-low-exit-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    @property
    def signal_value(self) -> float:
        return float(self.signal.value)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdWeeklyGateDailyCrossLowExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdWeeklyGateDailyCrossLowExitLong(Strategy):
    """Weekly MACD gate with daily golden-cross entry and low-based stop.

    FMZ index 4138 (多级动态MACD趋势跟踪量化策略结合52周高低位延展研判系统-Multi-Level-Dynamic-MACD-Trend-Following-Strategy-with-52-Week-High-Low-Extension-Analysis-System.md).
    Executable Pine enters long when weekly MACD line is above signal and daily MACD
    golden cross fires; on daily death cross the stop is set to that bar low; 52-week
    high/low plot block is commented out in source and omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL`` with weekly MACD on ``1-WEEK-LAST-EXTERNAL``.

    Managed runtime contract: the single long opening goes only through the shared
    capital-fraction decision with the Runtime exposure snapshot, only when not long
    and with no pending orders. The source death-cross low stop is kept; because it is
    only armed after a death cross, a ``stop_loss_pct`` stop from the actual average
    fill (``avg_px_open``) is checked on every completed daily bar. Exits cancel open
    orders and close reduce-only, latching until actually flat with nothing pending.
    A net short or a net position without a strategy position record is closed through
    the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MacdWeeklyGateDailyCrossLowExitLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.daily_bar_type = config.bar_type
        self.weekly_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.weekly_bar_spec}",
        )
        self._daily_macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._weekly_macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._prev_daily_line: float | None = None
        self._prev_daily_signal: float | None = None
        self._weekly_bullish = False
        self._vol_stop_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.daily_bar_type:
                self._update_daily(data, trade=False)
            elif data.bar_type == self.weekly_bar_type:
                self._update_weekly(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._update_weekly(bar, trade=True)
            return
        if bar.bar_type != self.daily_bar_type:
            return
        self._update_daily(bar, trade=True)

    def _update_weekly(self, bar: Bar, *, trade: bool) -> None:
        del trade
        close = bar.close.as_double()
        self._weekly_macd.update_raw(close)
        if not self._weekly_macd.initialized:
            return
        self._weekly_bullish = self._weekly_macd.line > self._weekly_macd.signal_value

    def _update_daily(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_line = self._prev_daily_line
        prev_signal = self._prev_daily_signal
        self._daily_macd.update_raw(close)
        death_cross = False
        golden_cross = False
        if self._daily_macd.initialized:
            line = self._daily_macd.line
            signal = self._daily_macd.signal_value
            if prev_line is not None and prev_signal is not None:
                death_cross = prev_line >= prev_signal and line < signal
                golden_cross = _crossed_over(prev_line, prev_signal, line, signal)
            self._prev_daily_line = line
            self._prev_daily_signal = signal

        if not trade:
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if death_cross:
            self._vol_stop_price = low

        # Long-only: a net short is closed; the source low stop and the avg_px_open stop
        # (which also closes a position without a strategy record) share the exit latch.
        low_stop = self._vol_stop_price > 0.0 and low <= self._vol_stop_price
        stop_hit = is_long and (low_stop or self._stop_hit(low))
        if self._exit_pending or is_short or stop_hit:
            self._vol_stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = False

        if not is_long and self._weekly_bullish and golden_cross and not self._has_pending():
            self._enter_long(close)

        if not self.portfolio.is_net_long(self.config.instrument_id):
            self._vol_stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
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

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._daily_macd.reset()
        self._weekly_macd.reset()
        self._prev_daily_line = None
        self._prev_daily_signal = None
        self._weekly_bullish = False
        self._vol_stop_price = 0.0
        self._exit_pending = False

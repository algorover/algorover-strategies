from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-macd-weekly-window-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class DualMacdWeeklyWindowLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    take_profit_pct: PositiveFloat = 30.0
    trailing_stop_pct: float = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMacdWeeklyWindowLong(Strategy):
    """Weekly MACD window with daily MACD exits and re-entries.

    FMZ index 3132 (基于双MACD量化交易策略Dual-MACD-Quantitative-Trading-Strategy.md).
    Initial long on weekly MACD golden cross; exit on daily MACD death cross; re-enter on
    daily golden cross while weekly MACD line remains above signal. Percent take-profit and
    low-based trailing stop per Pine defaults (stop-loss input disabled). Chart TF ``period: 1d``
    drives daily MACD; weekly MACD uses ``1-WEEK-LAST-EXTERNAL`` bars.

    2026-08-13: Bracket TP/trailing-stop hits use bar high/low (Pine ``strategy.exit``), not
    close-only checks; daily MACD death cross precedes bracket evaluation like Pine ``close``.

    Opening orders (weekly entry and daily re-entry) go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source take-profit
    and trailing stop are kept; the added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed daily bar breaches the percentage below the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMacdWeeklyWindowLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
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
        self._prev_weekly_line: float | None = None
        self._prev_weekly_signal: float | None = None
        self._trading_window = False
        self._trailing_stop_price = 0.0
        self._entry_price = 0.0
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
                self._advance(data, trade=False)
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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None:
            return
        sell_cond, re_entry_cond = signals

        if is_long:
            if sell_cond:
                self._close_long()
                is_long = False
            elif self._bracket_hit(high=bar.high.as_double(), low=bar.low.as_double()):
                self._close_long()
                is_long = False

        if self._has_pending():
            return

        if not is_long and re_entry_cond and self._trading_window:
            self._enter_long(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self._entry_price = 0.0
        self._trailing_stop_price = 0.0
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Unexpected short or a net position without a strategy record: exit rather
            # than hold it unprotected (the strategy is long-only).
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _update_weekly(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        prev_line = self._prev_weekly_line
        prev_signal = self._prev_weekly_signal
        self._weekly_macd.update_raw(close)
        if not self._weekly_macd.initialized:
            return

        line = self._weekly_macd.line
        signal = self._weekly_macd.signal_value
        self._trading_window = line > signal

        buy_cond = False
        if prev_line is not None and prev_signal is not None:
            buy_cond = _crossed_over(prev_line, prev_signal, line, signal)

        self._prev_weekly_line = line
        self._prev_weekly_signal = signal

        if not trade or self._exit_pending or self._has_pending() or not buy_cond:
            return
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            return
        self._enter_long(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        """Update daily MACD; return ``(sell_cond, re_entry_cond)`` for a tradable bar."""
        close = bar.close.as_double()
        prev_line = self._prev_daily_line
        prev_signal = self._prev_daily_signal
        self._daily_macd.update_raw(close)
        if not self._daily_macd.initialized:
            return None

        line = self._daily_macd.line
        signal = self._daily_macd.signal_value
        sell_cond = re_entry_cond = False
        if prev_line is not None and prev_signal is not None:
            sell_cond = _crossed_under(prev_line, prev_signal, line, signal)
            re_entry_cond = _crossed_over(prev_line, prev_signal, line, signal)

        self._prev_daily_line = line
        self._prev_daily_signal = signal
        if not trade:
            return None
        return sell_cond, re_entry_cond

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            return False

        tp_pct = float(self.config.take_profit_pct)
        if tp_pct > 0.0 and high >= entry * (1.0 + tp_pct / 100.0):
            return True

        trail_pct = float(self.config.trailing_stop_pct)
        if trail_pct > 0.0:
            stop_candidate = low * (1.0 - trail_pct / 100.0)
            if self._trailing_stop_price <= 0.0:
                self._trailing_stop_price = stop_candidate
            else:
                self._trailing_stop_price = max(self._trailing_stop_price, stop_candidate)
            if low <= self._trailing_stop_price:
                return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self._entry_price = price
        self._trailing_stop_price = 0.0

    def _close_long(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._trailing_stop_price = 0.0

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
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._daily_macd.reset()
        self._weekly_macd.reset()
        self._prev_daily_line = None
        self._prev_daily_signal = None
        self._prev_weekly_line = None
        self._prev_weekly_signal = None
        self._trading_window = False
        self._trailing_stop_price = 0.0
        self._entry_price = 0.0
        self._exit_pending = False

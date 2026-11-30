from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma915-ema200-reentry-flip"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Sma915Ema200ReentryFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 15
    filter_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class Sma915Ema200ReentryFlip(Strategy):
    """SMA9/15 cross with EMA200 filter, opposite-cross exits and EMA-side re-entry.

    FMZ index 4982 (神经均线交叉趋势跟踪策略结合EMA过滤系统-Neural-Moving-Average-Crossover-
    Trend-Following-Strategy-with-EMA-Filtering-System.md). Long on ``crossover(sma9, sma15)``
    above EMA200; short mirror below. Re-enter when ``barssince(cross) > 0`` and price stays on
    the EMA200 side. Close long/short on opposite SMA cross. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; signal flips close reduce-only first
    and open only once flat; an added ``stop_loss_pct`` from the average fill latches
    reduce-only closes.
    """

    def __init__(self, config: Sma915Ema200ReentryFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self._sma_fast = SimpleMovingAverage(int(config.fast_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_length))
        self._ema_filter = ExponentialMovingAverage(int(config.filter_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._bars_since_bull: int | None = None
        self._bars_since_bear: int | None = None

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
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if signals is None or self._has_pending():
            return

        if (signals["close_long"] and side == 1) or (signals["close_short"] and side == -1):
            # The source waits for the pending close before any new entry.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signals["long"] and side != 1:
            self._reverse_to(1, side, close)
        elif signals["short"] and side != -1:
            self._reverse_to(-1, side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._ema_filter.update_raw(close)
        if not all(x.initialized for x in (self._sma_fast, self._sma_slow, self._ema_filter)):
            return None

        fast_val = float(self._sma_fast.value)
        slow_val = float(self._sma_slow.value)
        filter_val = float(self._ema_filter.value)
        bullish_cross = bearish_cross = False
        if prev_fast is not None and prev_slow is not None:
            bullish_cross = _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            bearish_cross = _crossed_under(prev_fast, prev_slow, fast_val, slow_val)

        if bullish_cross:
            self._bars_since_bull = 0
        elif self._bars_since_bull is not None:
            self._bars_since_bull += 1
        if bearish_cross:
            self._bars_since_bear = 0
        elif self._bars_since_bear is not None:
            self._bars_since_bear += 1

        above = close > filter_val
        below = close < filter_val
        long_sig = short_sig = close_long = close_short = False
        if trade:
            buy_signal = bullish_cross and above
            sell_signal = bearish_cross and below
            buy_reentry = (
                self._bars_since_bull is not None
                and self._bars_since_bull > 0
                and above
                and not bullish_cross
            )
            sell_reentry = (
                self._bars_since_bear is not None
                and self._bars_since_bear > 0
                and below
                and not bearish_cross
            )
            long_sig = buy_signal or buy_reentry
            short_sig = sell_signal or sell_reentry
            close_long = bearish_cross
            close_short = bullish_cross

        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "close_long": close_long, "close_short": close_short}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._ema_filter.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._bars_since_bull = None
        self._bars_since_bear = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None

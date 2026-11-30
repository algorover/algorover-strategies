from __future__ import annotations

import math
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


STRATEGY_SLUG = "sma-cross-candle-angle-bracket-long"


class SmaCrossCandleAngleBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 0.25
    target_pct: PositiveFloat = 0.25
    angle_threshold: PositiveFloat = 30.0
    warmup_days: PositiveInt = 90
    entry_stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossCandleAngleBracketLong(Strategy):
    """SMA cross long with slow-MA angle and candlestick pattern filter.

    FMZ index 3535 (Moving-Average-Crossover-Strategy-with-Intraday-Candlestick-Patterns.md).
    Pine long on ``crossover(fast, slow)`` with ``ma_angle >= threshold`` and pin-bar /
    marubozu / full-body patterns; ``strategy.exit`` percent bracket only (``sell_signal``
    crossunder is plot-only). Long-only. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-14: refresh percent bracket from each bar ``close`` while long
    (Pine re-issues ``strategy.exit`` every bar, not only at entry).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source percent bracket is re-anchored to every bar close, so it cannot bound a
    loss; the added ``entry_stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar low breaches the percentage below the actual average
    entry (``avg_px_open``), then latches (cancel orders, keep closing) until flat with
    nothing pending. A position without a strategy record, or an unexpected short, is
    closed through the same latch.
    """

    def __init__(self, config: SmaCrossCandleAngleBracketLongConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.1 <= config.entry_stop_loss_pct < 100.0:
            raise ValueError("entry_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_bar: tuple[float, float, float, float] | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        if is_long and not risk_exit and not self._exit_pending:
            self._refresh_brackets(close)
            if self._bracket_hit(high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = self.portfolio.is_net_long(trade_id)

        buy_signal = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = False
        if buy_signal is None or self._has_pending():
            return
        if buy_signal and not is_long and self._enter(close):
            self._refresh_brackets(close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_bar = self._prev_bar

        self._fast.update_raw(close)
        self._slow.update_raw(close)

        buy_signal = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and prev_fast is not None
            and prev_slow is not None
            and prev_bar is not None
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            crossed = prev_fast <= prev_slow and fast_val > slow_val
            ma_angle = abs(180.0 * (math.atan(prev_slow - slow_val) / math.pi))
            pattern = self._pattern_ok(open_, high, low, close, prev_bar)
            buy_signal = crossed and ma_angle >= float(self.config.angle_threshold) and pattern

        if self._fast.initialized:
            self._prev_fast = float(self._fast.value)
        if self._slow.initialized:
            self._prev_slow = float(self._slow.value)
        self._prev_bar = (open_, high, low, close)

        if not trade:
            return None
        if not self._fast.initialized or not self._slow.initialized or prev_bar is None:
            return False
        return buy_signal

    def _pattern_ok(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        prev_bar: tuple[float, float, float, float],
    ) -> bool:
        prev_open, prev_high, prev_low, prev_close = prev_bar
        body = abs(open_ - close)
        prev_body = abs(prev_open - prev_close)

        pin_bar = body > 2.0 * prev_body
        high_tail = max(open_, close) - high > body * 1.5
        low_tail = low - min(open_, close) > body * 1.5
        is_pin = pin_bar and high_tail and low_tail

        marubozu = body > prev_body * 0.75
        no_upper = high == max(open_, close)
        no_lower = low == min(open_, close)
        is_marubozu = marubozu and no_upper and no_lower

        full_body = body > prev_body * 0.95
        return is_pin or is_marubozu or full_body

    def _refresh_brackets(self, close: float) -> None:
        self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._take_profit_price = close * (1.0 + float(self.config.target_pct) / 100.0)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        pct = float(self.config.entry_stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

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
        self._prev_bar = None
        self._clear_brackets()
        self._exit_pending = False

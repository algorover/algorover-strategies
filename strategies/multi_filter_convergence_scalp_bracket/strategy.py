from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-filter-convergence-scalp-bracket"


class MultiFilterConvergenceScalpBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    volume_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    min_atr_pct: PositiveFloat = 0.01
    rsi_buy_max: PositiveFloat = 70.0
    rsi_sell_min: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiFilterConvergenceScalpBracket(Strategy):
    """Multi-filter convergence entries with percent bracket exits.

    FMZ index 4339 (Multi-Filter-Convergence-Scalping-Strategy-Technical-Analysis-Approach.md).
    Long when close above SMA trend, RSI below 70, volume above average, bullish engulfing-style
    candle, and ATR exceeds ``min_atr_pct`` of close; short symmetric. Bracket stop/limit set at
    signal close. Pine ``minVolatility=2.0`` absolute points (TSLA-scale) converted to
    ``min_atr_pct=0.01`` for crypto. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The bracket stop is the
    loss exit: a completed-bar breach cancels open orders and closes reduce-only,
    latching until flat with nothing pending, with no entry on that bar. A take-profit
    close or a reversal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with no pending orders. After a restart the
    bracket is rebuilt from the actual average fill (``avg_px_open``); a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MultiFilterConvergenceScalpBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction between 0 and 1")
        if config.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be positive")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._trend = SimpleMovingAverage(int(config.trend_length))
        self._volume = SimpleMovingAverage(int(config.volume_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev: float | None = None
        self._rsi_count = 0
        self._rsi_initialized = False
        self._prev_open: float | None = None
        self._prev_close: float | None = None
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
        if self._has_pending():
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()

        stop_hit = False
        if in_position and self._stop_price <= 0.0:
            # Restart without bracket state: rebuild it from the actual average fill.
            entry = self._strategy_entry()
            if entry is None:
                stop_hit = True
            elif is_long:
                self._set_bracket_long(entry)
            else:
                self._set_bracket_short(entry)
        if is_long and self._stop_price > 0.0 and low <= self._stop_price:
            stop_hit = True
        elif is_short and self._stop_price > 0.0 and high >= self._stop_price:
            stop_hit = True
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        buy_sig, sell_sig = signals
        was_long, was_short = is_long, is_short

        closing = False
        if is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price:
            closing, is_long = True, False
        elif is_short and self._take_profit_price > 0.0 and low <= self._take_profit_price:
            closing, is_short = True, False

        side = None
        if buy_sig and self.config.allow_long:
            if not was_long:
                side = OrderSide.BUY
        elif sell_sig and self.config.allow_short:
            if not was_short:
                side = OrderSide.SELL
        if not closing and side is None:
            return
        if closing or is_long or is_short:
            # Close first; a new opening is submitted only once actually flat.
            self._clear_bracket()
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _set_bracket_long(self, close: float) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        self._stop_price = close * (1.0 - sl)
        self._take_profit_price = close * (1.0 + tp)

    def _set_bracket_short(self, close: float) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        self._stop_price = close * (1.0 + sl)
        self._take_profit_price = close * (1.0 - tp)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _update_rsi(self, close: float) -> float:
        if self._rsi_prev is None:
            self._rsi_prev = close
            return 50.0
        change = close - self._rsi_prev
        self._rsi_prev = close
        period = int(self.config.rsi_length)
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._rsi_count += 1
        if self._rsi_count <= period:
            self._rsi_up += gain
            self._rsi_down += loss
            if self._rsi_count == period:
                self._rsi_up /= period
                self._rsi_down /= period
                self._rsi_initialized = True
        else:
            self._rsi_up = (self._rsi_up * (period - 1) + gain) / period
            self._rsi_down = (self._rsi_down * (period - 1) + loss) / period
            self._rsi_initialized = True
        if not self._rsi_initialized:
            return 50.0
        if self._rsi_down == 0.0:
            return 100.0
        if self._rsi_up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self._rsi_up / self._rsi_down)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._trend.update_raw(close)
        self._volume.update_raw(volume)
        self._atr.handle_bar(bar)
        rsi = self._update_rsi(close)

        if (
            not self._trend.initialized
            or not self._volume.initialized
            or not self._atr.initialized
            or self._prev_open is None
            or self._prev_close is None
        ):
            self._prev_open = open_px
            self._prev_close = close
            return None

        trend = float(self._trend.value)
        atr = float(self._atr.value)
        is_bullish = close > trend
        is_bearish = close < trend
        is_rsi_ok_buy = rsi < float(self.config.rsi_buy_max)
        is_rsi_ok_sell = rsi > float(self.config.rsi_sell_min)
        is_high_volume = volume > float(self._volume.value)
        is_volatile = atr > close * float(self.config.min_atr_pct)
        bullish_pattern = open_px < self._prev_close and close > self._prev_open
        bearish_pattern = open_px > self._prev_close and close < self._prev_open

        buy_sig = is_bullish and is_rsi_ok_buy and is_high_volume and bullish_pattern and is_volatile
        sell_sig = is_bearish and is_rsi_ok_sell and is_high_volume and bearish_pattern and is_volatile

        self._prev_open = open_px
        self._prev_close = close
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open(self, side: OrderSide, close: float) -> None:
        """Anchor the bracket at the signal close, then submit one sized opening."""
        if side == OrderSide.BUY:
            self._set_bracket_long(close)
        else:
            self._set_bracket_short(close)
        if not self._enter(side, close):
            self._clear_bracket()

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._trend.reset()
        self._volume.reset()
        self._atr.reset()
        self._rsi_up = self._rsi_down = 0.0
        self._rsi_prev = None
        self._rsi_count = 0
        self._rsi_initialized = False
        self._prev_open = None
        self._prev_close = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None

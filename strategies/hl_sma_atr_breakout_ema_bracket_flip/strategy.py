from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hl-sma-atr-breakout-ema-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class HlSmaAtrBreakoutEmaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_length: PositiveInt = 10
    use_trend_filter: bool = True
    cooldown_bars: PositiveInt = 15
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.2
    ema_fast_period: PositiveInt = 50
    ema_slow_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.01
    break_even_pct: PositiveFloat = 0.005
    break_even_buffer_pct: PositiveFloat = 0.0002
    trading_start_hour: int = 2
    trading_end_hour: int = 14
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HlSmaAtrBreakoutEmaBracketFlip(Strategy):
    """High/low SMA breakout with EMA trend filter and percent brackets.

    FMZ index 4156 (Multi-Dimensional-Adaptive-Trend-Following-and-Risk-Management-Strategy.md).
    Long on ``crossover(close, sma(high,len)+atr*1.2)`` with EMA50/200 stack; short on low band
    crossunder; cooldown and UTC hour window; break-even stop after profit threshold.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine ``fixedSL/fixedTP`` mintick points
    converted to ``stop_loss_pct``/``take_profit_pct`` for crypto perps.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite breakout closes the
    open position reduce-only first and opens the new side (arming its brackets)
    only once ``on_position_closed`` proves the account flat with no pending
    orders. The existing percent+ATR stop, break-even stop and target fixed at
    entry are kept as the loss exit; a hit cancels orders and latches reduce-only
    closes until actually flat, with no entry on that path. After a restart without
    recorded brackets they are rebuilt from the actual average fill and current ATR.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: HlSmaAtrBreakoutEmaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0 or not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("stop_loss_pct and take_profit_pct are fractions in (0, 1)")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.trend_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._last_trade_bar = -10_000
        self._bar_index = 0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._break_even_armed = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._entry_price <= 0.0:
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                atr_adj = (
                    float(self._atr.value) * float(self.config.atr_multiplier)
                    if self._atr.initialized else 0.0
                )
                self._set_bracket(entry=average, long=is_long, atr_adj=atr_adj)
        hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        atr_adj = float(signals["atr_adj"])
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        else:
            return
        self._last_trade_bar = self._bar_index
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr_adj)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, atr_adj)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Arm the break-even stop once in profit, then test the stop and target."""
        if self._entry_price <= 0.0:
            return False
        if long:
            be_trigger = self._entry_price * (1.0 + float(self.config.break_even_pct))
            if not self._break_even_armed and high >= be_trigger:
                self._break_even_armed = True
                self._stop_price = self._entry_price * (
                    1.0 + float(self.config.break_even_buffer_pct)
                )
            return low <= self._stop_price or high >= self._take_profit_price
        be_trigger = self._entry_price * (1.0 - float(self.config.break_even_pct))
        if not self._break_even_armed and low <= be_trigger:
            self._break_even_armed = True
            self._stop_price = self._entry_price * (
                1.0 - float(self.config.break_even_buffer_pct)
            )
        return high >= self._stop_price or low <= self._take_profit_price

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_bracket()
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*deferred)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _average_fill(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _hour_allowed(self, ts_event: int) -> bool:
        hour = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).hour
        return int(self.config.trading_start_hour) <= hour < int(self.config.trading_end_hour)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        length = int(self.config.trend_length)
        if len(self._highs) < length or not self._atr.initialized:
            return None
        if self.config.use_trend_filter and (
            not self._ema_fast.initialized or not self._ema_slow.initialized
        ):
            return None

        sma_high = sum(self._highs) / length
        sma_low = sum(self._lows) / length
        atr_adj = float(self._atr.value) * float(self.config.atr_multiplier)
        upper = sma_high + atr_adj
        lower = sma_low - atr_adj
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if prev_close is None or prev_upper is None or prev_lower is None:
            return None

        ema_fast = float(self._ema_fast.value) if self._ema_fast.initialized else close
        ema_slow = float(self._ema_slow.value) if self._ema_slow.initialized else close
        strong = (not self.config.use_trend_filter) or (
            close > ema_fast and ema_fast > ema_slow
        )
        weak = (not self.config.use_trend_filter) or (
            close < ema_fast and ema_fast < ema_slow
        )
        can_trade = (self._bar_index - self._last_trade_bar) > int(self.config.cooldown_bars)
        time_ok = self._hour_allowed(bar.ts_event)
        long_cond = (
            _crossed_over(prev_close, prev_upper, close, upper)
            and strong
            and time_ok
            and can_trade
        )
        short_cond = (
            _crossed_under(prev_close, prev_lower, close, lower)
            and weak
            and time_ok
            and can_trade
        )
        if not trade:
            return None
        return {"long": long_cond, "short": short_cond, "atr_adj": atr_adj}

    def _set_bracket(self, *, entry: float, long: bool, atr_adj: float) -> None:
        self._entry_price = entry
        self._break_even_armed = False
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - sl) - atr_adj
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl) + atr_adj
            self._take_profit_price = entry * (1.0 - tp)

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._break_even_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr_adj: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
            self._set_bracket(entry=price, long=side == OrderSide.BUY, atr_adj=atr_adj)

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
        self._highs.clear()
        self._lows.clear()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._last_trade_bar = -10_000
        self._bar_index = 0
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None

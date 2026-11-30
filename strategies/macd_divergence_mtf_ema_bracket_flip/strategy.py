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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-divergence-mtf-ema-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdDivergenceMtfEmaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 5
    slow_ema_length: PositiveInt = 10
    daily_ema_length: PositiveInt = 100
    use_daily_filter: bool = True
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    lookback: PositiveInt = 14
    profit_multiplier: PositiveFloat = 6.0
    long_stop_pct: PositiveFloat = 0.02
    short_stop_pct: PositiveFloat = 0.01
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdDivergenceMtfEmaBracketFlip(Strategy):
    """MACD histogram divergence with MTF EMA filters and trailing brackets.

    FMZ index 5777 (麦克风散架与多时间框架均线策略MACD-Dissipation-and-Multi-Time-
    Frame-Moving-Average-Strategy.md). Bullish/bearish MACD histogram divergences gated
    by 15m/1h/daily EMA alignment; ratcheting swing stop and profit-multiple take-profit
    while in position. Source ``period: 1h`` with 15m/1h/D security feeds → primary
    ``1-HOUR-LAST-EXTERNAL`` plus 15m and daily subscriptions.
    Review 2026-08-21: feed MACD signal before ``initialized`` gate; evaluate divergence
    against prior-cycle peaks before rolling ``prior_*`` on zero crosses.

    Managed runtime contract: entries open only when flat with no pending orders
    and go through the shared capital-fraction decision with the Runtime exposure
    snapshot. A swing-stop or take-profit touch cancels open orders and closes
    reduce-only, latching until actually flat with nothing pending. A net position
    without recorded bracket state for its side or without a strategy position
    record (restart) is closed through the same latch; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    orphan-position close.
    """

    def __init__(self, config: MacdDivergenceMtfEmaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not (0.0001 <= config.long_stop_pct < 1.0 and 0.0001 <= config.short_stop_pct < 1.0):
            raise ValueError("long_stop_pct and short_stop_pct must be at least 0.0001 and below 1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_bar_type = BarType.from_str(f"{config.instrument_id}-{config.fast_bar_spec}")
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._daily_ema = ExponentialMovingAverage(int(config.daily_ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = SimpleMovingAverage(int(config.macd_signal_length))
        lb = int(config.lookback)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._ma15: float | None = None
        self._ma60: float | None = None
        self._ma_daily: float | None = None
        self._prev_hist: float | None = None
        self._highest_top = 0.0
        self._prior_top = 0.0
        self._highest_top_close = 0.0
        self._prior_top_close = 0.0
        self._lowest_bottom = 0.0
        self._prior_bottom = 0.0
        self._lowest_bottom_close = 0.0
        self._prior_bottom_close = 0.0
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._short_stop = 0.0
        self._short_tp = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.fast_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.fast_bar_type)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.fast_bar_type:
            self._fast_ema.update_raw(data.close.as_double())
            if self._fast_ema.initialized:
                self._ma15 = float(self._fast_ema.value)
        elif data.bar_type == self.daily_bar_type:
            self._daily_ema.update_raw(data.close.as_double())
            if self._daily_ema.initialized:
                self._ma_daily = float(self._daily_ema.value)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.fast_bar_type:
            self._fast_ema.update_raw(bar.close.as_double())
            if self._fast_ema.initialized:
                self._ma15 = float(self._fast_ema.value)
            return
        if bar.bar_type == self.daily_bar_type:
            self._daily_ema.update_raw(bar.close.as_double())
            if self._daily_ema.initialized:
                self._ma_daily = float(self._daily_ema.value)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        long_sig, short_sig = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = in_position and (
            self._orphaned(is_long=is_long)
            or self._bracket_hit(long=is_long, high=high, low=low)
        )
        if self._exit_pending or exit_now:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig and self.config.allow_long and not is_long and not is_short:
            self._enter(OrderSide.BUY, close, high=high, low=low)
        elif short_sig and self.config.allow_short and not is_short and not is_long:
            self._enter(OrderSide.SELL, close, high=high, low=low)

        if self.portfolio.is_net_long(self.config.instrument_id):
            self._refresh_long_brackets(close, low)
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._refresh_short_brackets(close, high)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._slow_ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)

        long_sig = short_sig = False
        if (
            self._slow_ema.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._ma15 is not None
        ):
            self._ma60 = float(self._slow_ema.value)
            macd = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd)
            if not self._macd_signal.initialized:
                return long_sig, short_sig

            hist = macd - float(self._macd_signal.value)
            prev_hist = self._prev_hist if self._prev_hist is not None else hist
            zero_cross = _crossed_over(prev_hist, 0.0, hist, 0.0) or _crossed_under(
                prev_hist,
                0.0,
                hist,
                0.0,
            )

            if zero_cross:
                self._highest_top = 0.0
                self._highest_top_close = 0.0
                self._lowest_bottom = 0.0
                self._lowest_bottom_close = 0.0
            elif hist > 0.0:
                if hist > self._highest_top:
                    self._highest_top = hist
                    self._highest_top_close = close
            elif hist < 0.0:
                if hist < self._lowest_bottom:
                    self._lowest_bottom = hist
                    self._lowest_bottom_close = close

            top = bottom = False
            if _crossed_under(prev_hist, 0.0, hist, 0.0):
                top = (
                    self._highest_top < self._prior_top
                    and self._highest_top_close > self._prior_top_close
                    and hist < prev_hist
                )
                self._prior_top = self._highest_top
                self._prior_top_close = self._highest_top_close
            if _crossed_over(prev_hist, 0.0, hist, 0.0):
                bottom = (
                    self._lowest_bottom > self._prior_bottom
                    and self._lowest_bottom_close < self._prior_bottom_close
                    and hist > prev_hist
                )
                self._prior_bottom = self._lowest_bottom
                self._prior_bottom_close = self._lowest_bottom_close

            bullish = self._ma15 > self._ma60
            bearish = self._ma15 < self._ma60
            if self.config.use_daily_filter and self._ma_daily is not None:
                bullish = bullish and self._ma60 > self._ma_daily
                bearish = bearish and self._ma60 < self._ma_daily

            if trade:
                flat = not self.portfolio.is_net_long(
                    self.config.instrument_id
                ) and not self.portfolio.is_net_short(self.config.instrument_id)
                if flat:
                    long_sig = bottom and bullish and self.config.allow_long
                    short_sig = top and bearish and self.config.allow_short

            self._prev_hist = hist

        return long_sig, short_sig

    def _refresh_long_brackets(self, close: float, low: float) -> None:
        if not self._lows:
            return
        swing = min(self._lows)
        candidate = swing * (1.0 - float(self.config.long_stop_pct))
        self._long_stop = candidate if self._long_stop == 0.0 else max(self._long_stop, candidate)
        entry = self._avg_entry() or close
        profit = entry + (entry - self._long_stop) * float(self.config.profit_multiplier)
        self._long_tp = profit if self._long_tp == 0.0 else max(self._long_tp, profit)

    def _refresh_short_brackets(self, close: float, high: float) -> None:
        if not self._highs:
            return
        swing = max(self._highs)
        candidate = swing * (1.0 + float(self.config.short_stop_pct))
        self._short_stop = candidate if self._short_stop == 0.0 else min(self._short_stop, candidate)
        entry = self._avg_entry() or close
        profit = entry - (self._short_stop - entry) * float(self.config.profit_multiplier)
        self._short_tp = profit if self._short_tp == 0.0 else min(self._short_tp, profit)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if long:
            if self._long_stop > 0.0 and low <= self._long_stop:
                return True
            return self._long_tp > 0.0 and high >= self._long_tp
        if self._short_stop > 0.0 and high >= self._short_stop:
            return True
        return self._short_tp > 0.0 and low <= self._short_tp

    def _orphaned(self, *, is_long: bool) -> bool:
        """A net position without a strategy record or bracket state is not held unprotected."""
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            return True
        return self._long_stop <= 0.0 if is_long else self._short_stop <= 0.0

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

    def _clear_brackets(self) -> None:
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._short_stop = 0.0
        self._short_tp = 0.0

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, *, high: float, low: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._clear_brackets()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        if side == OrderSide.BUY:
            self._refresh_long_brackets(price, low)
        else:
            self._refresh_short_brackets(price, high)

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


    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.fast_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._daily_ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._highs.clear()
        self._lows.clear()
        self._ma15 = None
        self._ma60 = None
        self._ma_daily = None
        self._prev_hist = None
        self._highest_top = 0.0
        self._prior_top = 0.0
        self._highest_top_close = 0.0
        self._prior_top_close = 0.0
        self._lowest_bottom = 0.0
        self._prior_bottom = 0.0
        self._lowest_bottom_close = 0.0
        self._prior_bottom_close = 0.0
        self._clear_brackets()
        self._exit_pending = False

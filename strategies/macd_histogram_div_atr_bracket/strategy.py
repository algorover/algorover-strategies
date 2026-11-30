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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-histogram-div-atr-bracket"


STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str = "stop_loss_pct") -> None:
    if not STOP_LOSS_PCT_MIN <= float(value) <= STOP_LOSS_PCT_MAX:
        raise ValueError(f"{name} must be within [{STOP_LOSS_PCT_MIN}, {STOP_LOSS_PCT_MAX}]")


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def _top_fractal(hist: tuple[float, ...], current: float) -> bool:
    if len(hist) < 5:
        return False
    h0, h1, h2, h3, h4 = hist[-1], hist[-2], hist[-3], hist[-4], hist[-5]
    return h4 < h2 and h3 < h2 and h2 > h1 and h2 > h0 and current > 0.0


def _bot_fractal(hist: tuple[float, ...], current: float) -> bool:
    if len(hist) < 5:
        return False
    h0, h1, h2, h3, h4 = hist[-1], hist[-2], hist[-3], hist[-4], hist[-5]
    return h4 > h2 and h3 > h2 and h2 < h1 and h2 < h0 and current < 0.0


class MacdHistogramDivAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 13
    slow_length: PositiveInt = 34
    signal_length: PositiveInt = 9
    div_length: PositiveInt = 5
    div_strength: PositiveFloat = 2.0
    atr_length: PositiveInt = 13
    atr_multiple: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdHistogramDivAtrBracket(Strategy):
    """MACD histogram fractal divergence with ATR brackets.

    FMZ index 4808 (毕达哥蜡烛图MACD指标背离趋势跟踪策略Demigod-Candlestick-MACD-Divergence-Trend-Following-Strategy.md).
    EMA MACD histogram fractal peaks/valleys vs price for regular divergence; long on
    bullish div + bottom fractal, short on bearish div + top fractal; ATR stop/limit.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: review — divergence no longer requires a fractal on the
    prior bar; compare against the immediately previous fractal peak (not two ago).

    Managed runtime contract (Strategy Refactor V3): one netting position. Openings
    are sized by the shared capital-fraction decision with the Runtime exposure
    snapshot (no account-balance reads); ATR brackets are recorded only for a
    submitted entry. A signal against an open position closes reduce-only first and
    opens the new side (with its signal-bar brackets) only once ``on_position_closed``
    proves the account flat with nothing pending (same bar only). Bracket exits cancel
    open orders and latch reduce-only closes until actually flat; a position without
    recorded brackets (e.g. after a restart) is closed via the latch.
    """

    def __init__(self, config: MacdHistogramDivAtrBracketConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        _validate_stop(config.atr_multiple, "atr_multiple")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = _PineEma(int(config.fast_length))
        self._slow_ema = _PineEma(int(config.slow_length))
        self._signal_ema = _PineEma(int(config.signal_length))
        self._atr_ema = _PineEma(int(config.atr_length))
        self._hist: deque[float] = deque(maxlen=32)
        self._highs: deque[float] = deque(maxlen=32)
        self._lows: deque[float] = deque(maxlen=32)
        self._prev_top_fractal_bar: int | None = None
        self._prev_bot_fractal_bar: int | None = None
        self._prev_top_hist: float | None = None
        self._prev_top_high: float | None = None
        self._prev_bot_hist: float | None = None
        self._prev_bot_low: float | None = None
        self._prev_close: float | None = None
        self._bar_index = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        trade_id = self.config.instrument_id
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            unprotected = self._stop_price <= 0.0 or self._take_profit_price <= 0.0
            if unprotected or self._bracket_hit(high=high, low=low, is_long=is_long):
                self._clear_brackets()
                self._latch_exit()
                return

        if signals is None:
            return
        long_sig, short_sig, stop, take = signals
        close = bar.close.as_double()

        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close, stop, take)
            else:
                self._open(OrderSide.BUY, close, stop, take)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close, stop, take)
            else:
                self._open(OrderSide.SELL, close, stop, take)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        macd_line = fast - slow
        signal_line = self._signal_ema.update(macd_line)
        histogram = macd_line - signal_line
        self._hist.append(histogram)
        self._highs.append(high)
        self._lows.append(low)

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        atr = self._atr_ema.update(tr) * float(self.config.atr_multiple)

        if len(self._hist) < 5:
            self._bar_index += 1
            return None

        hist_tuple = tuple(self._hist)
        top_fractal = _top_fractal(hist_tuple, histogram)
        bot_fractal = _bot_fractal(hist_tuple, histogram)
        peak_hist = self._hist[-3]
        peak_high = list(self._highs)[-3]
        valley_hist = self._hist[-3]
        valley_low = list(self._lows)[-3]

        div_strength = float(self.config.div_strength)
        div_length = int(self.config.div_length)
        bearish_div = False
        bullish_div = False

        if top_fractal and self._prev_top_hist is not None and self._prev_top_high is not None:
            bars_since = 0 if self._prev_top_fractal_bar is None else self._bar_index - self._prev_top_fractal_bar
            if bars_since > div_length:
                bearish_div = (
                    peak_high > self._prev_top_high + div_strength
                    and peak_hist < self._prev_top_hist / div_strength
                )

        if bot_fractal and self._prev_bot_hist is not None and self._prev_bot_low is not None:
            bars_since = 0 if self._prev_bot_fractal_bar is None else self._bar_index - self._prev_bot_fractal_bar
            if bars_since > div_length:
                bullish_div = (
                    valley_low < self._prev_bot_low - div_strength
                    and valley_hist > self._prev_bot_hist / div_strength
                )

        if top_fractal:
            self._prev_top_hist = peak_hist
            self._prev_top_high = peak_high
            self._prev_top_fractal_bar = self._bar_index
        if bot_fractal:
            self._prev_bot_hist = valley_hist
            self._prev_bot_low = valley_low
            self._prev_bot_fractal_bar = self._bar_index

        self._bar_index += 1

        if not trade:
            return None

        up = atr + high
        down = low - atr
        long_sig = bullish_div and bot_fractal
        short_sig = bearish_div and top_fractal
        long_stop = down
        long_take = up + atr
        short_stop = up
        short_take = down - atr

        if long_sig:
            return True, False, long_stop, long_take
        if short_sig:
            return False, True, short_stop, short_take
        return False, False, 0.0, 0.0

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

    def _open(self, side: OrderSide, close: float, stop: float, take: float) -> None:
        """Submit a sized entry and record its source brackets only when submitted."""
        if self._enter(side, close):
            self._stop_price = stop
            self._take_profit_price = take

    def _reverse(self, side: OrderSide, close: float, stop: float, take: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, close, stop, take)
        self._clear_brackets()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, stop, take = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._open(side, close, stop, take)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema.reset()
        self._atr_ema.reset()
        self._hist.clear()
        self._highs.clear()
        self._lows.clear()
        self._prev_top_fractal_bar = None
        self._prev_bot_fractal_bar = None
        self._prev_top_hist = None
        self._prev_top_high = None
        self._prev_bot_hist = None
        self._prev_bot_low = None
        self._prev_close = None
        self._bar_index = 0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

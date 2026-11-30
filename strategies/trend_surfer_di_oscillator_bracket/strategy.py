from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-surfer-di-oscillator-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _Rma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return None
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None


class _LagFreeSmooth:
    """Pine ``smooth(series, len)`` from Mawreez Trend Oscillator."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._f28: float | None = None
        self._f30: float | None = None
        self._f38: float | None = None
        self._f40: float | None = None
        self._f48: float | None = None
        self._f50: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, series: float) -> float | None:
        self._f28 = _ema_next(self._f28, series, self._length)
        self._f30 = _ema_next(self._f30, self._f28, self._length)
        v_c = self._f28 * 1.5 - self._f30 * 0.5
        self._f38 = _ema_next(self._f38, v_c, self._length)
        self._f40 = _ema_next(self._f40, self._f38, self._length)
        v10 = self._f38 * 1.5 - self._f40 * 0.5
        self._f48 = _ema_next(self._f48, v10, self._length)
        self._f50 = _ema_next(self._f50, self._f48, self._length)
        self.value = self._f48 * 1.5 - self._f50 * 0.5
        return self.value

    def reset(self) -> None:
        self._f28 = None
        self._f30 = None
        self._f38 = None
        self._f40 = None
        self._f48 = None
        self._f50 = None
        self.value = None


class TrendSurferDiOscillatorBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    high_period: PositiveInt = 168
    low_period: PositiveInt = 168
    trailing_atr_period: PositiveInt = 10
    trailing_atr_multiplier: PositiveFloat = 8.0
    fix_atr_period: PositiveInt = 10
    fix_atr_multiplier: PositiveFloat = 2.0
    di_length: PositiveInt = 14
    take_profit_pct: PositiveFloat = 100.0
    stop_loss_pct: float = 999.0
    fill_stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class TrendSurferDiOscillatorBracket(Strategy):
    """Trend Surfers trailing-stop context plus Mawreez DI oscillator entries.

    FMZ index 5180 (结合趋势和震荡的量化交易策略).
    Pine long when ``trailingStopLine < lowestLow`` and bullish candle with
    ``plus_di > minus_di``; short mirrors above ``highestHigh``. Internal
    ``inTrade`` state machine tracks Trend Surfers ATR trail/fixed stop lines.
    Percent take-profit (default 100) from Pine TP1; stop-loss default 999%
    leaves SL disabled. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    ADX/date-range/dashboard boilerplate omitted (defaults off or non-trading).
    Review 2026-08-20: DI = smooth(rma(+DM)/rma(TR)) — removed extra RMA on ratio.

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    The source TP / SL are measured from the actual average fill; because the preset bracket
    (100% / 999%) is effectively inert, ``fill_stop_loss_pct`` (not in the source) is the
    effective loss exit with a reduce-only latch.
    """

    def __init__(self, config: TrendSurferDiOscillatorBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_pct < 0.1:
            raise ValueError("stop_loss_pct must be at least 0.1")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        hp = int(config.high_period)
        lp = int(config.low_period)
        self._highs: deque[float] = deque(maxlen=hp + 1)
        self._lows: deque[float] = deque(maxlen=lp + 1)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._trailing_atr = _Rma(int(config.trailing_atr_period))
        self._fix_atr = _Rma(int(config.fix_atr_period))
        self._plus_dm = _Rma(int(config.di_length))
        self._minus_dm = _Rma(int(config.di_length))
        self._tr = _Rma(int(config.di_length))
        self._plus_smooth = _LagFreeSmooth(3)
        self._minus_smooth = _LagFreeSmooth(3)
        self._in_trade = 0
        self._long_trailing_stop = 0.0
        self._short_trailing_stop = 999999.9
        self._trailing_stop_line: float | None = None
        self._fixed_stop_line: float | None = None
        self._first_price = 0.0
        self._first_fix_atr = 0.0
        self._prev_in_trade = 0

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        closing = False
        if (is_long or is_short) and self._source_bracket_hit(high, low, is_long=is_long):
            closing = True
            is_long = is_short = False
        if self._has_pending():
            if closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return

        long_sig, short_sig = state
        side = None
        if long_sig and not is_long:
            closing = closing or is_short
            side = OrderSide.BUY
        elif short_sig and not is_short:
            closing = closing or is_long
            side = OrderSide.SELL
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close if self._prev_close is not None else close

        self._highs.append(high)
        self._lows.append(low)

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._trailing_atr.update(tr)
        self._fix_atr.update(tr)

        up = high - self._prev_high if self._prev_high is not None else 0.0
        down = self._prev_low - low if self._prev_low is not None else 0.0
        plus_dm = up if up > 0.0 and up > down else 0.0
        minus_dm = down if down > 0.0 and down > up else 0.0
        self._plus_dm.update(plus_dm)
        self._minus_dm.update(minus_dm)
        tr_val = self._tr.update(tr)
        plus_di: float | None = None
        minus_di: float | None = None
        if tr_val and tr_val > 0.0 and self._plus_dm.initialized and self._minus_dm.initialized:
            plus_di = self._plus_smooth.update(self._plus_dm.value / tr_val)  # type: ignore[operator]
            minus_di = self._minus_smooth.update(self._minus_dm.value / tr_val)  # type: ignore[operator]

        highest_high = max(list(self._highs)[:-1]) if len(self._highs) > int(self.config.high_period) else None
        lowest_low = min(list(self._lows)[:-1]) if len(self._lows) > int(self.config.low_period) else None

        long_break = (
            highest_high is not None
            and self._prev_close is not None
            and _crossed_over(self._prev_close, highest_high, close, highest_high)
        )
        short_break = (
            lowest_low is not None
            and self._prev_close is not None
            and _crossed_under(self._prev_close, lowest_low, close, lowest_low)
        )

        trailing_atr = (
            self._trailing_atr.value * float(self.config.trailing_atr_multiplier)
            if self._trailing_atr.initialized
            else None
        )
        fix_atr = (
            self._fix_atr.value * float(self.config.fix_atr_multiplier)
            if self._fix_atr.initialized
            else None
        )

        prev_fixed = self._fixed_stop_line
        prev_long_trail = self._long_trailing_stop

        if long_break or short_break:
            if self._in_trade == 0:
                self._in_trade = 1 if long_break else -1
                if self._in_trade != 0 and fix_atr is not None:
                    self._first_price = close
                    self._first_fix_atr = fix_atr

        if self._in_trade == 1 and (
            short_break
            or (
                prev_fixed is not None
                and trailing_atr is not None
                and low <= max(prev_fixed, prev_long_trail)
            )
        ):
            self._in_trade = 0

        if self._in_trade == -1 and (
            long_break
            or (
                prev_fixed is not None
                and trailing_atr is not None
                and high >= min(prev_fixed, self._short_trailing_stop)
            )
        ):
            self._in_trade = 0

        if self._in_trade == 1 and trailing_atr is not None:
            stop_value = close - trailing_atr
            self._long_trailing_stop = max(stop_value, self._long_trailing_stop)
        else:
            self._long_trailing_stop = 0.0

        if self._in_trade == -1 and trailing_atr is not None:
            stop_value = close + trailing_atr
            self._short_trailing_stop = min(stop_value, self._short_trailing_stop)
        else:
            self._short_trailing_stop = 999999.9

        self._trailing_stop_line = None
        self._fixed_stop_line = None
        if self._in_trade != 0:
            if self._in_trade != self._prev_in_trade and self._in_trade != 0:
                self._first_price = close
                if fix_atr is not None:
                    self._first_fix_atr = fix_atr
            if self._in_trade == 1:
                self._fixed_stop_line = self._first_price - self._first_fix_atr
                self._trailing_stop_line = self._long_trailing_stop
            else:
                self._fixed_stop_line = self._first_price + self._first_fix_atr
                self._trailing_stop_line = self._short_trailing_stop

        self._prev_in_trade = self._in_trade
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        if not trade:
            return None
        if (
            highest_high is None
            or lowest_low is None
            or plus_di is None
            or minus_di is None
            or self._trailing_stop_line is None
        ):
            return False, False

        trend_long = self._trailing_stop_line < lowest_low and close > prev_close
        trend_short = self._trailing_stop_line > highest_high and close < prev_close
        osc_long = plus_di > minus_di
        osc_short = plus_di < minus_di
        return trend_long and osc_long, trend_short and osc_short

    def _source_bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent TP / SL (inert at the 100 / 999 preset) from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return high * 100.0 >= entry * (100.0 + tp) or (
                sl < 100.0 and low * 100.0 <= entry * (100.0 - sl)
            )
        return low * 100.0 <= entry * (100.0 - tp) or high * 100.0 >= entry * (100.0 + sl)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        pct = float(self.config.fill_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._trailing_atr.reset()
        self._fix_atr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._tr.reset()
        self._plus_smooth.reset()
        self._minus_smooth.reset()
        self._in_trade = 0
        self._long_trailing_stop = 0.0
        self._short_trailing_stop = 999999.9
        self._trailing_stop_line = None
        self._fixed_stop_line = None
        self._first_price = 0.0
        self._first_fix_atr = 0.0
        self._prev_in_trade = 0

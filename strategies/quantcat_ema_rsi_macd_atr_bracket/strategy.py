from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quantcat-ema-rsi-macd-atr-bracket"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        assert self.value is not None
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class QuantcatEmaRsiMacdAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    lookback_value: PositiveInt = 60
    min_ma: PositiveInt = 20
    mid_ma: PositiveInt = 40
    max_ma: PositiveInt = 60
    max_no_cross: PositiveInt = 2
    rsi_length: PositiveInt = 14
    bull_rsi_min: float = 50.0
    bull_rsi_max: float = 60.0
    bear_rsi_min: float = 40.0
    bear_rsi_max: float = 50.0
    macd_midline_bull_pct: float = -0.000008
    macd_midline_bear_pct: float = 0.000008
    atr_length: PositiveInt = 14
    stop_mult: PositiveFloat = 0.6
    target_mult: PositiveFloat = 2.2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuantcatEmaRsiMacdAtrBracket(Strategy):
    """QuantCat EMA crossover-count momentum with daily ATR bracket exits.

    FMZ index 3627 (Quantitative-Momentum-Trend-Trading-Strategy.md). Executable Pine v3:
    filtered ``crossover/crossunder(close, ema)`` entries with rolling cross counts, RSI band,
    and MACD midline filters; ``strategy.exit`` ATR stop/limit from ``security(..., \"D\", atr)``.
    Source chart ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; daily ATR via ``1-DAY`` feed.
    Pine typo ``ema75_crossover_sum`` in bear-50 branch kept verbatim. Pine MACD midline
    ``-0.5``/``0.5`` (price units) converted to ``macd_midline_*_pct`` of close (~BTC 60k).
    Managed ``order_fraction`` replaces Pine sizing.
    Changelog 2026-08-17 review: MACD midline absolute thresholds → close-relative pct.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The entry-fixed
    daily-ATR bracket is the loss exit; a position without bracket state (e.g. after a
    restart) rebuilds it from the actual average entry with the current daily ATR, or is
    closed when ATR is unavailable; a net position without a strategy position record is
    closed. Bracket exits latch until flat with nothing pending.
    """

    def __init__(self, config: QuantcatEmaRsiMacdAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_mult < 0.01:
            raise ValueError("stop_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr_bar_type = _derive_bar_type(config.instrument_id, config.atr_bar_spec)
        lookback = int(config.lookback_value)
        self._ema25 = ExponentialMovingAverage(int(config.min_ma))
        self._ema50 = ExponentialMovingAverage(int(config.mid_ma))
        self._ema75 = ExponentialMovingAverage(int(config.max_ma))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._daily_atr = _WilderAtr(int(config.atr_length))
        self._daily_atr_value = 0.0
        self._cross25_over: deque[int] = deque(maxlen=lookback)
        self._cross50_over: deque[int] = deque(maxlen=lookback)
        self._cross75_over: deque[int] = deque(maxlen=lookback)
        self._cross25_under: deque[int] = deque(maxlen=lookback)
        self._cross50_under: deque[int] = deque(maxlen=lookback)
        self._cross75_under: deque[int] = deque(maxlen=lookback)
        self._prev_close: float | None = None
        self._prev_ema25: float | None = None
        self._prev_ema50: float | None = None
        self._prev_ema75: float | None = None
        self._long_stop_price: float | None = None
        self._long_target_price: float | None = None
        self._short_stop_price: float | None = None
        self._short_target_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None


    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.atr_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.atr_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.atr_bar_type:
            self._update_daily_atr(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.atr_bar_type:
            self._update_daily_atr(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_condition, short_condition = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if long_condition is None:
            return

        atr = self._daily_atr_value
        if atr <= 0.0:
            return

        if short_condition:
            self._long_stop_price = self._long_target_price = None
        elif long_condition and not is_long:
            self._long_stop_price = close - atr * float(self.config.stop_mult)
            self._long_target_price = close + atr * float(self.config.target_mult)

        if long_condition:
            self._short_stop_price = self._short_target_price = None
        elif short_condition and not is_short:
            self._short_stop_price = close + atr * float(self.config.stop_mult)
            self._short_target_price = close - atr * float(self.config.target_mult)

        if not self._has_pending():
            if long_condition and not is_long:
                if is_short:
                    self._flip(OrderSide.BUY, close)
                else:
                    self._enter(OrderSide.BUY, close)
            elif short_condition and not is_short:
                if is_long:
                    self._flip(OrderSide.SELL, close)
                else:
                    self._enter(OrderSide.SELL, close)

    def _update_daily_atr(self, bar: Bar) -> None:
        val = self._daily_atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if val is not None:
            self._daily_atr_value = val

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | tuple[None, None]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_25 = self._prev_ema25
        prev_50 = self._prev_ema50
        prev_75 = self._prev_ema75

        self._ema25.update_raw(close)
        self._ema50.update_raw(close)
        self._ema75.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not (
            self._ema25.initialized
            and self._ema50.initialized
            and self._ema75.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            self._commit_prev(close)
            return None, None

        ema25 = float(self._ema25.value)
        ema50 = float(self._ema50.value)
        ema75 = float(self._ema75.value)
        rsi = float(self._rsi.value)
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._commit_prev(close, ema25, ema50, ema75)
            return None, None

        signal_line = float(self._macd_signal.value)
        bullish_macd = macd_line > signal_line and macd_line > close * float(
            self.config.macd_midline_bull_pct
        )
        bearish_macd = macd_line < signal_line and macd_line < close * float(
            self.config.macd_midline_bear_pct
        )

        cross25 = cross50 = cross75 = False
        under25 = under50 = under75 = False
        if prev_close is not None and prev_25 is not None:
            cross25 = _crossed_over(prev_close, prev_25, close, ema25)
            under25 = _crossed_under(prev_close, prev_25, close, ema25)
        if prev_close is not None and prev_50 is not None:
            cross50 = _crossed_over(prev_close, prev_50, close, ema50)
            under50 = _crossed_under(prev_close, prev_50, close, ema50)
        if prev_close is not None and prev_75 is not None:
            cross75 = _crossed_over(prev_close, prev_75, close, ema75)
            under75 = _crossed_under(prev_close, prev_75, close, ema75)

        self._cross25_over.append(1 if cross25 else 0)
        self._cross50_over.append(1 if cross50 else 0)
        self._cross75_over.append(1 if cross75 else 0)
        self._cross25_under.append(1 if under25 else 0)
        self._cross50_under.append(1 if under50 else 0)
        self._cross75_under.append(1 if under75 else 0)

        if len(self._cross25_over) < int(self.config.lookback_value):
            self._commit_prev(close, ema25, ema50, ema75)
            return None, None

        s25o = sum(self._cross25_over)
        s50o = sum(self._cross50_over)
        s75o = sum(self._cross75_over)
        s25u = sum(self._cross25_under)
        s50u = sum(self._cross50_under)
        s75u = sum(self._cross75_under)
        max_no = int(self.config.max_no_cross)

        bull25 = (
            s25o < s50o
            and s25o < s75o
            and s25o < max_no
            and cross25
            and rsi > float(self.config.bull_rsi_min)
            and rsi < float(self.config.bull_rsi_max)
            and bullish_macd
        )
        bull50 = (
            s50o < s25o
            and s50o < s75o
            and s50o < max_no
            and cross50
            and rsi > float(self.config.bull_rsi_min)
            and not bull25
            and rsi < float(self.config.bull_rsi_max)
            and bullish_macd
        )
        bull75 = (
            s75o < s25o
            and s75o < s50o
            and s75o < max_no
            and cross75
            and rsi > float(self.config.bull_rsi_min)
            and not bull25
            and not bull50
            and rsi < float(self.config.bull_rsi_max)
            and bullish_macd
        )

        bear25 = (
            s25u < s50u
            and s25u < s75u
            and s25u < max_no
            and under25
            and rsi < float(self.config.bear_rsi_max)
            and rsi > float(self.config.bear_rsi_min)
            and bearish_macd
        )
        bear50 = (
            s50u < s25u
            and s50u < s75o
            and s50u < max_no
            and under50
            and rsi < float(self.config.bear_rsi_max)
            and not bear25
            and rsi > float(self.config.bear_rsi_min)
            and bearish_macd
        )
        bear75 = (
            s75u < s25u
            and s75u < s50u
            and s75u < max_no
            and under75
            and rsi < float(self.config.bear_rsi_max)
            and not bear25
            and not bear50
            and rsi > float(self.config.bear_rsi_min)
            and bearish_macd
        )

        self._commit_prev(close, ema25, ema50, ema75)
        if not trade:
            return None, None
        long_condition = bull25 or bull50 or bull75
        short_condition = bear25 or bear50 or bear75
        return long_condition, short_condition

    def _commit_prev(
        self,
        close: float,
        ema25: float | None = None,
        ema50: float | None = None,
        ema75: float | None = None,
    ) -> None:
        self._prev_close = close
        if ema25 is not None:
            self._prev_ema25 = ema25
        if ema50 is not None:
            self._prev_ema50 = ema50
        if ema75 is not None:
            self._prev_ema75 = ema75

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Entry-fixed ATR bracket; missing bracket state is rebuilt from the actual fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            if self._long_stop_price is None or self._long_target_price is None:
                if not self._rebuild_brackets(float(positions[0].avg_px_open), long=True):
                    return True
            return low <= self._long_stop_price or high >= self._long_target_price
        if self._short_stop_price is None or self._short_target_price is None:
            if not self._rebuild_brackets(float(positions[0].avg_px_open), long=False):
                return True
        return high >= self._short_stop_price or low <= self._short_target_price

    def _rebuild_brackets(self, entry: float, *, long: bool) -> bool:
        """Rebuild the source bracket from avg_px_open with the current daily ATR."""
        atr = self._daily_atr_value
        if entry <= 0.0 or atr <= 0.0:
            return False
        stop = atr * float(self.config.stop_mult)
        target = atr * float(self.config.target_mult)
        if long:
            self._long_stop_price = entry - stop
            self._long_target_price = entry + target
        else:
            self._short_stop_price = entry + stop
            self._short_target_price = entry - target
        return True

    def _clear_brackets(self) -> None:
        self._long_stop_price = self._long_target_price = None
        self._short_stop_price = self._short_target_price = None

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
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
        self.unsubscribe_bars(self.atr_bar_type)

    def on_reset(self) -> None:
        self._ema25.reset()
        self._ema50.reset()
        self._ema75.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._daily_atr.reset()
        self._daily_atr_value = 0.0
        self._cross25_over.clear()
        self._cross50_over.clear()
        self._cross75_over.clear()
        self._cross25_under.clear()
        self._cross50_under.clear()
        self._cross75_under.clear()
        self._prev_close = None
        self._prev_ema25 = None
        self._prev_ema50 = None
        self._prev_ema75 = None
        self._long_stop_price = None
        self._long_target_price = None
        self._short_stop_price = None
        self._short_target_price = None
        self._exit_pending = False
        self._deferred_entry = None

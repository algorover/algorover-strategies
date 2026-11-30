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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "liquidity-atr-daybreak-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class LiquidityAtrDaybreakBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    liquidity_period: PositiveInt = 20
    atr_length: PositiveInt = 14
    atr_threshold: PositiveFloat = 0.3
    take_profit_mult: PositiveFloat = 0.25
    stop_loss_mult: PositiveFloat = 0.75
    swing_lookback: PositiveInt = 30
    vol_sma_length: PositiveInt = 20
    vol_filter: bool = True
    session_filter: bool = True
    session_start_hour: PositiveInt = 9
    session_end_hour: PositiveInt = 12
    risk_reward_ratio: PositiveFloat = 2.0
    atr_stop_multiplier: PositiveFloat = 1.5
    use_trend_filter: bool = True
    use_rsi_filter: bool = False
    rsi_period: PositiveInt = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    ema_trend_length: PositiveInt = 50
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LiquidityAtrDaybreakBracket(Strategy):
    """Liquidity ATR breakout/retest plus first-bar-of-day breakout brackets.

    FMZ index 4830 (流动性动态风险管理多因子交易策略). Two executable Pine legs:
    (1) liquidity-base/apex ATR breakout or retest with optional volume and UTC
    session window; (2) first bar of calendar day high/low breakout+retest with
    optional EMA50 and RSI filters and ATR-buffer brackets. Orphan pre-header
    Pine lines ignored. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-20: clear daybreak brackets when the liquidity leg opens or
    closes a position so stale TP/SL levels cannot exit a liquidity trade.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An entry on a bar that started in a
    position (liquidity reversal, or re-entry after a take-profit close) closes
    reduce-only first and is deferred until ``on_position_closed`` proves the account
    flat with no pending orders. The source stop levels (liquidity ``_liq_sl`` and
    daybreak ``_day_sl``) are kept; a stop hit, or an open position with no recorded
    bracket state after a restart, cancels open orders and latches reduce-only
    closing until flat with nothing pending; no entry on that path.
    2026-09-26: Strategy Refactor V3 managed sizing, close-then-open, exit latch.
    """

    def __init__(self, config: LiquidityAtrDaybreakBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        liq = int(config.liquidity_period)
        swing = int(config.swing_lookback)
        vol_len = int(config.vol_sma_length)
        self._lows: deque[float] = deque(maxlen=liq)
        self._highs: deque[float] = deque(maxlen=liq)
        self._swing_lows: deque[float] = deque(maxlen=swing)
        self._swing_highs: deque[float] = deque(maxlen=swing)
        self._volumes: deque[float] = deque(maxlen=vol_len)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._atr14 = AverageTrueRange(14)
        self._ema50 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_liquidity_base: float | None = None
        self._prev_apex: float | None = None
        self._in_liquidity_trade = False
        self._liq_tp = 0.0
        self._liq_sl = 0.0
        self._day_tp = 0.0
        self._day_sl = 0.0
        self._day_side: str = "flat"
        self._day_of_month: int | None = None
        self._first_high = 0.0
        self._first_low = 0.0
        self._first_candle_captured = False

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        if self._exit_pending:
            in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return

        state = self._advance(bar, trade=True)

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        was_in_position = is_long or is_short

        if was_in_position and self._liq_tp <= 0.0 and self._day_sl <= 0.0:
            # Open position without recorded bracket state (e.g. restart): do not hold unprotected.
            self._stop_exit()
            return
        if state is None:
            return

        if is_long and self._liq_tp > 0.0:
            if close <= self._liq_sl:
                self._stop_exit()
                return
            if close >= self._liq_tp:
                self.close_all_positions(trade_id, reduce_only=True)
                self._in_liquidity_trade = False
                self._liq_tp = self._liq_sl = 0.0
                self._clear_day_bracket()
                is_long = False
        if is_short and self._liq_tp > 0.0:
            if close >= self._liq_sl:
                self._stop_exit()
                return
            if close <= self._liq_tp:
                self.close_all_positions(trade_id, reduce_only=True)
                self._in_liquidity_trade = False
                self._liq_tp = self._liq_sl = 0.0
                self._clear_day_bracket()
                is_short = False

        if is_long or is_short:
            stop_hit, target_hit = self._day_bracket_state(long=is_long, high=high, low=low)
            if stop_hit:
                self._stop_exit()
                return
            if target_hit:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_day_bracket()
                is_long = is_short = False

        liq_buy, liq_sell, atr_val, liq_base, apex = state["liquidity"]
        day_buy, day_sell, day_sl, day_tp = state["daybreak"]

        if liq_buy and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._clear_day_bracket()
            self._open(OrderSide.BUY, close, defer=was_in_position)
            self._in_liquidity_trade = True
            self._liq_tp = close + atr_val * float(self.config.take_profit_mult)
            self._liq_sl = liq_base - atr_val * float(self.config.stop_loss_mult)
            is_long = True
            is_short = False
        elif liq_sell and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._clear_day_bracket()
            self._open(OrderSide.SELL, close, defer=was_in_position)
            self._in_liquidity_trade = True
            self._liq_tp = close - atr_val * float(self.config.take_profit_mult)
            self._liq_sl = apex + atr_val * float(self.config.stop_loss_mult)
            is_short = True
            is_long = False

        if day_buy and not is_long and not is_short:
            self._open(OrderSide.BUY, close, defer=was_in_position)
            self._day_side = "long"
            self._day_sl = day_sl
            self._day_tp = day_tp
        elif day_sell and not is_short and not is_long:
            self._open(OrderSide.SELL, close, defer=was_in_position)
            self._day_side = "short"
            self._day_sl = day_sl
            self._day_tp = day_tp

    def _open(self, side: OrderSide, close: float, *, defer: bool) -> None:
        if defer:
            # The bar started in a position: open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stop_exit(self) -> None:
        self._in_liquidity_trade = False
        self._liq_tp = self._liq_sl = 0.0
        self._clear_day_bracket()
        self._latch_exit(True)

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

    def _advance(self, bar: Bar, trade: bool) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).day

        self._lows.append(low)
        self._highs.append(high)
        self._swing_lows.append(low)
        self._swing_highs.append(high)
        self._volumes.append(volume)
        self._atr.handle_bar(bar)
        self._atr14.handle_bar(bar)
        self._ema50.update_raw(close)
        self._rsi.update_raw(close)

        liq_len = int(self.config.liquidity_period)
        swing_len = int(self.config.swing_lookback)
        vol_len = int(self.config.vol_sma_length)

        if (
            len(self._lows) < liq_len
            or len(self._swing_lows) < swing_len
            or len(self._volumes) < vol_len
            or not self._atr.initialized
            or not self._atr14.initialized
            or self._prev_close is None
            or self._prev_liquidity_base is None
            or self._prev_apex is None
        ):
            if len(self._lows) >= liq_len:
                self._prev_liquidity_base = min(self._lows)
                self._prev_apex = max(self._highs)
            self._prev_close = close
            self._update_first_candle(day, high, low)
            return None

        liquidity_base = min(self._lows)
        apex = max(self._highs)
        hh = max(self._swing_highs)
        ll = min(self._swing_lows)
        atr_val = float(self._atr.value)
        vol_ok = volume > sum(self._volumes) / len(self._volumes)
        session_ok = (
            int(self.config.session_start_hour) <= hour <= int(self.config.session_end_hour)
            or not self.config.session_filter
        )
        vol_gate = vol_ok or not self.config.vol_filter

        breakout_up = close > liquidity_base + atr_val * float(self.config.atr_threshold)
        point_of_release = (
            _crossed_over(self._prev_close, self._prev_liquidity_base, close, liquidity_base)
            and breakout_up
        )
        retest_buy = (
            close > liquidity_base
            and close < hh
            and not self._in_liquidity_trade
        )
        liq_buy = (point_of_release or retest_buy) and vol_gate and session_ok

        breakout_down = close < apex - atr_val * float(self.config.atr_threshold)
        clean_break = (
            _crossed_under(self._prev_close, self._prev_apex, close, apex)
            and breakout_down
        )
        retest_sell = (
            close < apex
            and close > ll
            and not self._in_liquidity_trade
        )
        liq_sell = (clean_break or retest_sell) and vol_gate and session_ok

        self._update_first_candle(day, high, low)
        day_buy, day_sell, day_sl, day_tp = self._daybreak_signals(close, low, high)

        self._prev_close = close
        self._prev_liquidity_base = liquidity_base
        self._prev_apex = apex

        if not trade:
            return None

        return {
            "liquidity": (liq_buy, liq_sell, atr_val, liquidity_base, apex),
            "daybreak": (day_buy, day_sell, day_sl, day_tp),
        }

    def _update_first_candle(self, day: int, high: float, low: float) -> None:
        if self._day_of_month is None or day != self._day_of_month:
            self._day_of_month = day
            self._first_high = high
            self._first_low = low
            self._first_candle_captured = True

    def _daybreak_signals(
        self, close: float, low: float, high: float,
    ) -> tuple[bool, bool, float, float]:
        if not self._first_candle_captured:
            return False, False, 0.0, 0.0

        f_high = self._first_high
        f_low = self._first_low
        prev_close = self._prev_close
        if prev_close is None:
            return False, False, 0.0, 0.0

        buy_breakout = _crossed_over(prev_close, f_high, close, f_high)
        sell_breakdown = _crossed_under(prev_close, f_low, close, f_low)
        buy_retest = low <= f_high and close > f_high
        sell_retest = high >= f_low and close < f_low

        long_filter = (
            not self.config.use_trend_filter
            or close > float(self._ema50.value)
        )
        short_filter = (
            not self.config.use_trend_filter
            or close < float(self._ema50.value)
        )
        rsi_pct = float(self._rsi.value) * 100.0 if self._rsi.initialized else 50.0
        rsi_long_ok = (
            not self.config.use_rsi_filter
            or rsi_pct < float(self.config.rsi_oversold)
        )
        rsi_short_ok = (
            not self.config.use_rsi_filter
            or rsi_pct > float(self.config.rsi_overbought)
        )
        buy_signal = buy_breakout and buy_retest and long_filter and rsi_long_ok
        sell_signal = sell_breakdown and sell_retest and short_filter and rsi_short_ok

        stop_buffer = float(self._atr14.value) * float(self.config.atr_stop_multiplier)
        candle_range = f_high - f_low
        rr = float(self.config.risk_reward_ratio)
        stop_buy = f_low - stop_buffer
        tp_buy = f_high + candle_range * rr
        stop_sell = f_high + stop_buffer
        tp_sell = f_low - candle_range * rr
        return buy_signal, sell_signal, stop_buy if buy_signal else stop_sell, tp_buy if buy_signal else tp_sell

    def _day_bracket_state(self, *, long: bool, high: float, low: float) -> tuple[bool, bool]:
        """Return (stop_hit, target_hit) for the daybreak bracket."""
        if self._day_tp <= 0.0 or self._day_sl <= 0.0:
            return False, False
        if long:
            return low <= self._day_sl, high >= self._day_tp
        return high >= self._day_sl, low <= self._day_tp

    def _clear_day_bracket(self) -> None:
        self._day_tp = 0.0
        self._day_sl = 0.0
        self._day_side = "flat"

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
        self._lows.clear()
        self._highs.clear()
        self._swing_lows.clear()
        self._swing_highs.clear()
        self._volumes.clear()
        self._atr.reset()
        self._atr14.reset()
        self._ema50.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_liquidity_base = None
        self._prev_apex = None
        self._in_liquidity_trade = False
        self._liq_tp = 0.0
        self._liq_sl = 0.0
        self._clear_day_bracket()
        self._day_of_month = None
        self._first_high = 0.0
        self._first_low = 0.0
        self._first_candle_captured = False
        self._exit_pending = False
        self._deferred_entry = None

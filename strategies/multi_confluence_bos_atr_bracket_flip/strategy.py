from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-confluence-bos-atr-bracket-flip"


@dataclass
class _Ohlc:
    open: float
    high: float
    low: float
    close: float


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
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
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class MultiConfluenceBosAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 672
    atr_multiplier: PositiveFloat = 1.5
    fvg_length: PositiveInt = 240
    fvg_threshold_pct: PositiveFloat = 0.001
    ob_length: PositiveInt = 240
    ob_threshold_pct: PositiveFloat = 0.001
    sweep_length: PositiveInt = 240
    bos_length: PositiveInt = 240
    min_conditions: PositiveInt = 2
    debug_mode: bool = False
    profit_goal_usd: PositiveFloat = 3000.0
    trailing_threshold_usd: PositiveFloat = 2500.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiConfluenceBosAtrBracketFlip(Strategy):
    """Multi-condition FVG/order-block/sweep confluence with BOS and ATR brackets.

    FMZ index 4233 (Multi-Technical-Indicator-Dynamic-Stop-Loss-Futures-Trading-Strategy.md).
    Long/short when >=2 confluence flags plus BOS align with 15m or 1h EMA trend.
    ATR stop at 1.5x with 1R partial take-profit; 15m EMA trend via extra bar feed.
    Source ``period: 2d`` (unsupported on Binance) → ``1-HOUR-LAST-EXTERNAL``;
    base-bar lengths rescaled ×48 (2880m/60m). HTF EMA lengths stay 20/50 on 15m/1h feeds.
    Deviations: NQ contract sizing → managed ``order_fraction``; 30-minute time exit omitted
    on hourly bars; ``stopsTrailing`` account cap omitted; account profit goal / trailing use
    the configured USD thresholds on Runtime portfolio equity (first value observed after
    start as the baseline).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The 1R partial take-profit is a
    reduce-only order sized from the actual position. The ATR stop (the source loss exit,
    moved to breakeven after the partial), the account exits, and a position with no armed
    stop or no strategy position record (e.g. after a restart) cancel open orders and close
    reduce-only, latched until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    equity from the Runtime portfolio instead of account balance, unarmed-position
    protection and exit latch.
    """

    def __init__(self, config: MultiConfluenceBosAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        symbol = str(config.instrument_id.symbol)
        venue = config.instrument_id.venue
        self._htf1_bar_type = BarType.from_str(f"{symbol}.{venue}-15-MINUTE-LAST-EXTERNAL")
        hist_cap = max(
            int(config.fvg_length) + 2,
            int(config.ob_length) + 2,
            int(config.sweep_length) + 1,
            3,
        )
        self._bars: deque[_Ohlc] = deque(maxlen=hist_cap + 1)
        self._lows_window: deque[float] = deque(maxlen=int(config.sweep_length) + 1)
        self._highs_window: deque[float] = deque(maxlen=int(config.sweep_length) + 1)
        self._atr = _WilderAtr(int(config.atr_length))
        self._htf1_ema20 = ExponentialMovingAverage(20)
        self._htf1_ema50 = ExponentialMovingAverage(50)
        self._htf2_ema20 = ExponentialMovingAverage(20)
        self._htf2_ema50 = ExponentialMovingAverage(50)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_armed = False
        self._partial_taken = False
        self._starting_balance: float | None = None
        self._peak_equity = 0.0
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
        self.request_bars(self._htf1_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self._htf1_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self._htf1_bar_type:
                self._update_htf1(data.close.as_double())
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self._htf1_bar_type:
            self._update_htf1(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._starting_balance is None:
            equity = self._equity()
            if equity is not None:
                self._starting_balance = equity
                self._peak_equity = equity
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        account_exit = self._account_exit_hit()
        if in_position and not self._exit_pending:
            self._take_partial(high, low, is_long=is_long)
        exit_hit = in_position and (account_exit or self._stop_hit(high, low, is_long=is_long))
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _update_htf1(self, close: float) -> None:
        self._htf1_ema20.update_raw(close)
        self._htf1_ema50.update_raw(close)

    def _htf1_bullish(self) -> bool:
        return (
            self._htf1_ema20.initialized
            and self._htf1_ema50.initialized
            and float(self._htf1_ema20.value) > float(self._htf1_ema50.value)
        )

    def _htf2_bullish(self) -> bool:
        return (
            self._htf2_ema20.initialized
            and self._htf2_ema50.initialized
            and float(self._htf2_ema20.value) > float(self._htf2_ema50.value)
        )

    def _htf1_bearish(self) -> bool:
        return (
            self._htf1_ema20.initialized
            and self._htf1_ema50.initialized
            and float(self._htf1_ema20.value) < float(self._htf1_ema50.value)
        )

    def _htf2_bearish(self) -> bool:
        return (
            self._htf2_ema20.initialized
            and self._htf2_ema50.initialized
            and float(self._htf2_ema20.value) < float(self._htf2_ema50.value)
        )

    def _bar(self, offset: int) -> _Ohlc | None:
        if offset >= len(self._bars):
            return None
        return self._bars[-(offset + 1)]

    def _bullish_fvg(self) -> bool:
        threshold = float(self.config.fvg_threshold_pct)
        length = int(self.config.fvg_length)
        for i in range(1, length + 1):
            left = self._bar(i)
            gap = self._bar(i + 2)
            if left is None or gap is None:
                continue
            if left.low > gap.high and gap.high > 0.0:
                if (left.low - gap.high) / gap.high > threshold:
                    return True
        return False

    def _bearish_fvg(self) -> bool:
        threshold = float(self.config.fvg_threshold_pct)
        length = int(self.config.fvg_length)
        for i in range(1, length + 1):
            left = self._bar(i)
            gap = self._bar(i + 2)
            if left is None or gap is None:
                continue
            if left.high < gap.low and left.high > 0.0:
                if (gap.low - left.high) / left.high > threshold:
                    return True
        return False

    def _inverse_bullish_fvg(self) -> bool:
        length = int(self.config.fvg_length)
        for i in range(1, length + 1):
            mid = self._bar(i + 1)
            far = self._bar(i + 2)
            cur = self._bar(i)
            if mid is None or far is None or cur is None:
                continue
            if mid.high < far.low and cur.close > cur.open and cur.close > mid.high:
                return True
        return False

    def _inverse_bearish_fvg(self) -> bool:
        length = int(self.config.fvg_length)
        for i in range(1, length + 1):
            mid = self._bar(i + 1)
            far = self._bar(i + 2)
            cur = self._bar(i)
            if mid is None or far is None or cur is None:
                continue
            if mid.low > far.high and cur.close < cur.open and cur.close < mid.low:
                return True
        return False

    def _bullish_order_block(self) -> bool:
        threshold = float(self.config.ob_threshold_pct)
        length = int(self.config.ob_length)
        for i in range(1, length + 1):
            prev = self._bar(i + 1)
            cur = self._bar(i)
            if prev is None or cur is None or prev.close <= 0.0:
                continue
            if prev.close < prev.open:
                body = (prev.open - prev.close) / prev.close
                if body > threshold and cur.close > cur.open:
                    return True
        return False

    def _bearish_order_block(self) -> bool:
        threshold = float(self.config.ob_threshold_pct)
        length = int(self.config.ob_length)
        for i in range(1, length + 1):
            prev = self._bar(i + 1)
            cur = self._bar(i)
            if prev is None or cur is None or prev.open <= 0.0:
                continue
            if prev.close > prev.open:
                body = (prev.close - prev.open) / prev.open
                if body > threshold and cur.close < cur.open:
                    return True
        return False

    def _bullish_sweep(self) -> bool:
        cur = self._bar(0)
        prev = self._bar(1)
        if cur is None or prev is None or len(self._lows_window) < self._lows_window.maxlen:
            return False
        lows = list(self._lows_window)
        lowest = min(lows[:-2]) if len(lows) >= 3 else min(lows)
        return prev.low < lowest and cur.close > cur.open

    def _bearish_sweep(self) -> bool:
        cur = self._bar(0)
        prev = self._bar(1)
        if cur is None or prev is None or len(self._highs_window) < self._highs_window.maxlen:
            return False
        highs = list(self._highs_window)
        highest = max(highs[:-2]) if len(highs) >= 3 else max(highs)
        return prev.high > highest and cur.close < cur.open

    def _bullish_bos(self) -> bool:
        if self.config.debug_mode:
            cur = self._bar(0)
            prev = self._bar(1)
            return cur is not None and prev is not None and cur.close > cur.open and cur.close > prev.close
        cur = self._bar(0)
        prev1 = self._bar(1)
        prev2 = self._bar(2)
        if cur is None or prev1 is None or prev2 is None:
            return False
        return cur.high > prev2.high and prev1.low < prev2.low

    def _bearish_bos(self) -> bool:
        if self.config.debug_mode:
            cur = self._bar(0)
            prev = self._bar(1)
            return cur is not None and prev is not None and cur.close < cur.open and cur.close < prev.close
        cur = self._bar(0)
        prev1 = self._bar(1)
        prev2 = self._bar(2)
        if cur is None or prev1 is None or prev2 is None:
            return False
        return cur.low < prev2.low and prev1.high > prev2.high

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        low = bar.low.as_double()
        c = bar.close.as_double()
        self._bars.append(_Ohlc(o, h, low, c))
        self._lows_window.append(low)
        self._highs_window.append(h)
        self._htf2_ema20.update_raw(c)
        self._htf2_ema50.update_raw(c)
        atr = self._atr.update(h, low, c)
        min_hist = max(
            int(self.config.atr_length),
            int(self.config.fvg_length) + 2,
            int(self.config.ob_length) + 2,
            3,
        )
        if atr is None or len(self._bars) < min_hist:
            return None
        bullish_count = sum(
            (
                self._bullish_fvg(),
                self._inverse_bullish_fvg(),
                self._bullish_order_block(),
                self._bullish_sweep(),
            )
        )
        bearish_count = sum(
            (
                self._bearish_fvg(),
                self._inverse_bearish_fvg(),
                self._bearish_order_block(),
                self._bearish_sweep(),
            )
        )
        min_cond = 1 if self.config.debug_mode else int(self.config.min_conditions)
        bullish_bos = self._bullish_bos()
        bearish_bos = self._bearish_bos()
        long_sig = (
            bullish_count >= min_cond
            and bullish_bos
            and (self._htf1_bullish() or self._htf2_bullish())
        )
        short_sig = (
            bearish_count >= min_cond
            and bearish_bos
            and (self._htf1_bearish() or self._htf2_bearish())
        )
        if self.config.debug_mode:
            long_sig = long_sig or (bullish_bos and self._htf1_bullish())
            short_sig = short_sig or (bearish_bos and self._htf1_bearish())
        if not trade:
            return None
        return long_sig, short_sig

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        atr = float(self._atr.value or 0.0)
        distance = atr * float(self.config.atr_multiplier)
        if self.config.debug_mode:
            distance = price * 0.01
        self._entry_price = price
        self._partial_taken = False
        self._breakeven_armed = False
        if side == OrderSide.BUY:
            self._stop_price = price - distance
            self._take_profit_price = price + distance
        else:
            self._stop_price = price + distance
            self._take_profit_price = price - distance

    def _take_partial(self, high: float, low: float, *, is_long: bool) -> None:
        """Source 1R partial take-profit: close half and move the stop to the entry price."""
        if self._partial_taken or self._stop_price <= 0.0 or self._strategy_position() is None:
            return
        hit = high >= self._take_profit_price if is_long else low <= self._take_profit_price
        if not hit:
            return
        self._partial_taken = True
        self._breakeven_armed = True
        self._stop_price = self._entry_price
        self._partial_close(50.0)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._strategy_position() is None or self._stop_price <= 0.0:
            # No strategy record or no armed stop (e.g. restart): exit rather than hold.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _equity(self) -> float | None:
        if self.instrument is None:
            return None
        equity = self.portfolio.equity(venue=self.config.instrument_id.venue).get(
            self.instrument.settlement_currency,
        )
        return None if equity is None else equity.as_double()

    def _account_exit_hit(self) -> bool:
        if self._starting_balance is None:
            return False
        equity = self._equity()
        if equity is None:
            return False
        self._peak_equity = max(self._peak_equity, equity)
        if equity >= self._starting_balance + float(self.config.profit_goal_usd):
            return True
        if equity >= self._starting_balance + float(self.config.trailing_threshold_usd):
            trailing_stop = max(
                self._starting_balance, self._peak_equity - float(self.config.trailing_threshold_usd),
            )
            if equity <= trailing_stop:
                return True
        return False

    def _clear_exit_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_armed = False
        self._partial_taken = False

    def _partial_close(self, pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        pos = positions[0]
        raw_qty = float(pos.quantity) * (pct / 100.0)
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        self.unsubscribe_bars(self._htf1_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._lows_window.clear()
        self._highs_window.clear()
        self._atr.reset()
        self._htf1_ema20.reset()
        self._htf1_ema50.reset()
        self._htf2_ema20.reset()
        self._htf2_ema50.reset()
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_armed = False
        self._partial_taken = False
        self._starting_balance = None
        self._peak_equity = 0.0
        self._exit_pending = False
        self._deferred_entry = None

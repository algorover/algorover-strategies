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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-pattern-stat-bracket-flip"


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


def _median_quartiles(values: list[float]) -> tuple[float, float, float]:
    ordered = sorted(values)
    size = len(ordered)
    if size % 2 == 1:
        median = ordered[size // 2]
    else:
        median = (ordered[size // 2 - 1] + ordered[size // 2]) / 2.0
    q1 = ordered[size // 4]
    q3 = ordered[(3 * size) // 4]
    return median, q1, q3


def _pattern_signature(opens: list[float], closes: list[float]) -> list[float]:
    sig: list[float] = []
    for o, c in zip(opens, closes):
        if c > o:
            sig.append(1.0)
        elif c < o:
            sig.append(-1.0)
        else:
            sig.append(0.0)
    return sig


def _similarity(a: list[float], b: list[float]) -> float:
    if not a:
        return 0.0
    matches = sum(1.0 for x, y in zip(a, b) if x == y)
    return matches / len(a)


class FibPatternStatBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fib_lookback: PositiveInt = 93
    fib_level_low: PositiveFloat = 0.19
    fib_level_high: PositiveFloat = 0.8256
    use_break_strategy: bool = True
    pattern_length: PositiveInt = 5
    similarity_threshold: PositiveFloat = 0.7
    lookback_window: PositiveInt = 93
    stat_period: PositiveInt = 50
    stat_weight: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 1.0
    use_atr_for_sl: bool = True
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    use_trailing_stop: bool = True
    trailing_stop_pct: PositiveFloat = 1.5
    tp_step_pct: PositiveFloat = 0.5
    tp_levels: PositiveInt = 7
    tp_close_fraction: PositiveFloat = 0.1428
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class FibPatternStatBracketFlip(Strategy):
    """Fib touch/break plus pattern match and quartile stats — long/short flip.

    FMZ index 4692 (Fibonacci-Pattern-Statistical-Analysis-Strategy.md). Entries
    combine 19%/82.56% fib touch or break with candle-pattern similarity over a
    93-bar window and median/quartile stat weights; shorts require bearish stat
    weight. Exits use ATR or percent stop, optional trailing stop, and seven
    scaled take-profit slices. Unused Pine ``timeframe`` input ignored; source
    backtest ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    Take-profit slices are reduce-only partial closes of the entry quantity. A
    stop hit or the final take-profit cancels orders and latches reduce-only
    closes until actually flat; a position without recorded bracket state (e.g.
    after a restart) re-arms the stop from the actual average fill.
    """

    def __init__(self, config: FibPatternStatBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if config.tp_close_fraction > 1.0:
            raise ValueError("tp_close_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_hist = int(config.lookback_window) + int(config.pattern_length) + 5
        self._opens: deque[float] = deque(maxlen=max_hist)
        self._highs: deque[float] = deque(maxlen=max_hist)
        self._lows: deque[float] = deque(maxlen=max_hist)
        self._closes: deque[float] = deque(maxlen=max_hist)
        self._stat_closes: deque[float] = deque(maxlen=int(config.stat_period))
        self._fib_highs: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._fib_lows: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._atr = _WilderAtr(int(config.atr_length))
        self._pattern_direction = 0
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_close_stat: float | None = None
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._stop_price = 0.0
        self._tp_hits = 0
        self._is_long = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if not self._has_pending():
                self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long or is_short:
            if not self._rebuild_brackets_if_missing(is_long):
                self._clear_entry()
                self._advance(bar, trade=False)
                self._run_exit_latch(is_long, is_short)
                return
            self._is_long = is_long
            if self._manage_exits(high, low):
                self._clear_entry()
                self._advance(bar, trade=False)
                self._run_exit_latch(is_long, is_short)
                return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._arm_brackets(price, long=side == OrderSide.BUY)
        self._entry_qty = quantity.as_double()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _rebuild_brackets_if_missing(self, is_long: bool) -> bool:
        """Re-arm a missing stop (e.g. after restart) from the actual average fill.

        Returns False when no fill price is available, so the caller fails closed.
        """
        if self._entry_price > 0.0:
            return True
        average = self._average_fill()
        if average <= 0.0:
            return False
        self._arm_brackets(average, long=is_long)
        self._entry_qty = sum(abs(float(p.quantity)) for p in self._open_positions())
        return True

    def _arm_brackets(self, price: float, *, long: bool) -> None:
        self._entry_price = price
        self._tp_hits = 0
        self._is_long = long
        atr = self._atr.value or 0.0
        if self.config.use_atr_for_sl and atr > 0.0:
            mult = float(self.config.atr_multiplier)
            self._stop_price = price - atr * mult if long else price + atr * mult
        else:
            sl = float(self.config.stop_loss_pct) / 100.0
            self._stop_price = price * (1.0 - sl) if long else price * (1.0 + sl)

    def _tp_price(self, level_index: int) -> float:
        step = float(self.config.tp_step_pct) / 100.0
        move = (level_index + 1) * step
        if self._is_long:
            return self._entry_price * (1.0 + move)
        return self._entry_price * (1.0 - move)

    def _manage_exits(self, high: float, low: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        trade_id = self.config.instrument_id
        stop = self._stop_price
        if self.config.use_trailing_stop:
            trail_pct = float(self.config.trailing_stop_pct) / 100.0
            if self._is_long:
                trail = high - (high - self._entry_price) * trail_pct
                stop = max(stop, trail)
            else:
                trail = low + (self._entry_price - low) * trail_pct
                stop = min(stop, trail)
        if self._is_long and low <= stop:
            return True
        if not self._is_long and high >= stop:
            return True
        levels = int(self.config.tp_levels)
        while self._tp_hits < levels:
            target = self._tp_price(self._tp_hits)
            hit = high >= target if self._is_long else low <= target
            if not hit:
                break
            self._partial_close()
            self._tp_hits += 1
            if self._tp_hits >= levels or not self.portfolio.is_net_long(trade_id) and not self.portfolio.is_net_short(trade_id):
                return True
        return False

    def _partial_close(self) -> None:
        if self._entry_qty <= 0.0 or self.instrument is None:
            return
        raw = self._entry_qty * float(self.config.tp_close_fraction)
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if self._is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _clear_entry(self) -> None:
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._tp_hits = 0

    def _find_best_match(self) -> int:
        plen = int(self.config.pattern_length)
        if len(self._opens) < plen + 3:
            return 0
        opens = list(self._opens)
        closes = list(self._closes)
        curr = _pattern_signature(opens[-(plen + 1) : -1], closes[-(plen + 1) : -1])
        best_sim = 0.0
        direction = 0
        window = int(self.config.lookback_window)
        for offset in range(plen + 2, min(window + 1, len(opens) - plen)):
            if offset < plen * 2:
                continue
            hist = _pattern_signature(
                opens[-(offset + plen) : -offset],
                closes[-(offset + plen) : -offset],
            )
            sim = _similarity(curr, hist)
            if sim > best_sim and sim >= float(self.config.similarity_threshold):
                best_sim = sim
                next_close = closes[-(offset - plen - 1)]
                curr_close = closes[-(offset - plen)]
                if next_close > curr_close:
                    direction = 1
                elif next_close < curr_close:
                    direction = -1
        return direction

    def _stat_weights(self, close: float) -> tuple[float, float]:
        if len(self._stat_closes) < int(self.config.stat_period):
            return 0.0, 0.0
        values = list(self._stat_closes)
        median, q1, q3 = _median_quartiles(values)
        iqr = q3 - q1
        upper = q3 + 1.5 * iqr
        lower = q1 - 1.5 * iqr
        prior = self._prev_close_stat
        bull = bear = 0.0
        w = float(self.config.stat_weight)
        if prior is not None:
            if close > median and prior <= median:
                bull += w * 0.5
            if close < median and prior >= median:
                bear += w * 0.5
            if close > q3 and prior <= q3:
                bull += w * 0.3
            if close < q1 and prior >= q1:
                bear += w * 0.3
        if close > upper:
            bull += w * 0.2
        if close < lower:
            bear += w * 0.2
        return bull, bear

    def _advance(self, bar: Bar, *, trade: bool):
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_low = self._prev_low
        prior_high = self._prev_high
        self._atr.update(high, low, close)
        self._opens.append(open_)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._stat_closes.append(close)
        self._fib_highs.append(high)
        self._fib_lows.append(low)
        self._pattern_direction = self._find_best_match()
        fib = self._fib_levels()
        self._prev_low = low
        self._prev_high = high
        bull_w, bear_w = self._stat_weights(close)
        self._prev_close_stat = close
        if not trade or fib is None or prior_low is None or prior_high is None:
            return None
        fib_19, fib_8256, fib_19_reverse = fib
        bull = close > open_
        bear = close < open_
        fib_19_touch = prior_low > fib_19 and low <= fib_19
        fib_8256_touch = prior_high < fib_8256 and high >= fib_8256
        fib_19_reverse_touch = prior_high < fib_19_reverse and high >= fib_19_reverse
        fib_19_break = close < fib_19 and open_ > fib_19
        fib_8256_break = close > fib_8256 and open_ < fib_8256
        fib_19_reverse_break = close > fib_19_reverse and open_ < fib_19_reverse
        long_touch = (fib_19_touch or fib_19_reverse_touch) and bull
        long_break = self.config.use_break_strategy and (fib_19_break or fib_19_reverse_break) and bull
        short_touch = fib_19_touch and bear
        short_break = self.config.use_break_strategy and fib_19_break and bear
        long_fib = long_touch or long_break
        short_fib = short_touch or short_break
        pat = self._pattern_direction
        long_sig = long_fib and (pat == 1 or pat == 0)
        short_sig = short_fib and (pat == -1 or pat == 0) and bear_w > 0.0
        return long_sig, short_sig

    def _fib_levels(self) -> tuple[float, float, float] | None:
        length = int(self.config.fib_lookback)
        if len(self._fib_highs) < length or len(self._fib_lows) < length:
            return None
        fib_high = max(self._fib_highs)
        fib_low = min(self._fib_lows)
        diff = fib_high - fib_low
        low_ratio = float(self.config.fib_level_low)
        high_ratio = float(self.config.fib_level_high)
        fib_19 = fib_high - diff * low_ratio
        fib_8256 = fib_high - diff * high_ratio
        fib_19_reverse = fib_low + diff * low_ratio
        return fib_19, fib_8256, fib_19_reverse

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._stat_closes.clear()
        self._fib_highs.clear()
        self._fib_lows.clear()
        self._pattern_direction = 0
        self._prev_low = None
        self._prev_high = None
        self._prev_close_stat = None
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._stop_price = 0.0
        self._tp_hits = 0
        self._pending_reversal = None
        self._exit_pending = False

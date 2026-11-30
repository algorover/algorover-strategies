from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _DualHull:
    def __init__(self, period: int) -> None:
        self._period = period
        half = max(1, round(period / 2))
        root = max(1, round(sqrt(period)))
        self._half = deque(maxlen=half)
        self._full = deque(maxlen=period)
        self._half_prev = deque(maxlen=half)
        self._full_prev = deque(maxlen=period)
        self._fast = deque(maxlen=root)
        self._slow = deque(maxlen=root)
        self.fast: float | None = None
        self.slow: float | None = None

    @staticmethod
    def _wma(values: deque[float]) -> float:
        n = len(values)
        weights = sum(range(1, n + 1))
        return sum(v * (i + 1) for i, v in enumerate(values)) / weights

    def update(self, close: float, prev_close: float) -> tuple[float | None, float | None]:
        self._half.append(close)
        self._full.append(close)
        self._half_prev.append(prev_close)
        self._full_prev.append(prev_close)
        if (
            len(self._half) < self._half.maxlen
            or len(self._full) < self._full.maxlen
            or len(self._half_prev) < self._half_prev.maxlen
            or len(self._full_prev) < self._full_prev.maxlen
        ):
            return None, None
        diff = 2.0 * self._wma(self._half) - self._wma(self._full)
        diff_prev = 2.0 * self._wma(self._half_prev) - self._wma(self._full_prev)
        self._fast.append(diff)
        self._slow.append(diff_prev)
        if len(self._fast) < self._fast.maxlen or len(self._slow) < self._slow.maxlen:
            return None, None
        self.fast = self._wma(self._fast)
        self.slow = self._wma(self._slow)
        return self.fast, self.slow


class _Ichimoku:
    def __init__(
        self,
        conversion: int,
        base: int,
        lagging: int,
    ) -> None:
        self._conv_len = conversion
        self._base_len = base
        self._lag_len = lagging
        self._highs: deque[float] = deque(maxlen=max(conversion, base, lagging))
        self._lows: deque[float] = deque(maxlen=max(conversion, base, lagging))
        self.lead1 = 0.0
        self.lead2 = 0.0

    @staticmethod
    def _donchian(highs: list[float], lows: list[float], length: int) -> float:
        window_h = highs[-length:]
        window_l = lows[-length:]
        return (min(window_l) + max(window_h)) / 2.0

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        cap = max(self._conv_len, self._base_len, self._lag_len)
        if len(self._highs) < cap:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        conv = self._donchian(highs, lows, self._conv_len)
        base = self._donchian(highs, lows, self._base_len)
        self.lead1 = (conv + base) / 2.0
        self.lead2 = self._donchian(highs, lows, self._lag_len)

    @property
    def initialized(self) -> bool:
        cap = max(self._conv_len, self._base_len, self._lag_len)
        return len(self._highs) >= cap


class _MacdEma:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = fast
        self._slow = slow
        self._signal = signal
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._ema_signal: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._ema_fast = _ema_next(self._ema_fast, close, self._fast)
        self._ema_slow = _ema_next(self._ema_slow, close, self._slow)
        if self._ema_fast is None or self._ema_slow is None:
            return
        self.macd = self._ema_fast - self._ema_slow
        self._ema_signal = _ema_next(self._ema_signal, self.macd, self._signal)
        if self._ema_signal is None:
            return
        self.signal = self._ema_signal
        self.initialized = True


STRATEGY_SLUG = "hull-ichimoku-donchian-macd-short-flip"


class HullIchimokuDonchianMacdShortFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    hull_period: PositiveInt = 14
    decision_threshold: PositiveFloat = 0.001
    open_profit_stop_pct: PositiveFloat = 0.0167
    open_profit_target_pct: PositiveFloat = 0.8333
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    lagging_span2_periods: PositiveInt = 52
    macd_signal_length: PositiveInt = 9
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class HullIchimokuDonchianMacdShortFlip(Strategy):
    """Hull, Ichimoku cloud, MACD and daily-change consensus flip.

    FMZ index 3951 (Multi-Indicator-Short-Term-Algorithmic-Trading-Strategy.md).
    Long when fast Hull exceeds slow, daily confidence above threshold, close above
    slow Hull, Ichimoku lead1 above lead2, bullish bar (``open < close``), and MACD
    above signal; short is symmetric. Closes on stack reversal, confidence flip, or
    open-profit stop/target converted from Pine dollar thresholds to position pct.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``; daily filter via ``1-DAY`` bars.

    2026-08-18: Pine ``SL=-500`` / ``TP=25000`` open-profit dollars converted to
    ``0.0167`` / ``0.8333`` pct of a 30k notional (0.3 × 100k benchmark balance).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account (no reversal order). The
    existing open-profit stop/target and signal closes now latch: cancel open orders and
    keep closing reduce-only until flat with nothing pending, with no entry on that path.
    After a restart without a recorded entry price the stop is rebuilt from the cached
    position ``avg_px_open``; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart-safe
    open-profit stop.
    """

    def __init__(self, config: HullIchimokuDonchianMacdShortFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0 < config.open_profit_stop_pct < 1.0:
            raise ValueError("open_profit_stop_pct must be above 0 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._hull = _DualHull(int(config.hull_period))
        self._ichimoku = _Ichimoku(
            int(config.conversion_periods),
            int(config.base_periods),
            int(config.lagging_span2_periods),
        )
        self._macd = _MacdEma(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._prev_close: float | None = None
        self._daily_close: float | None = None
        self._prev_daily_close: float | None = None
        self._confidence = 0.0
        self._entry_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)
            elif data.bar_type == self.daily_bar_type:
                self._advance_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False

        if is_long or is_short:
            pnl_pct = self._open_profit_pct(bar.close.as_double(), is_long=is_long)
            stop_pct = float(self.config.open_profit_stop_pct)
            target_pct = float(self.config.open_profit_target_pct)
            if pnl_pct is None or pnl_pct <= -stop_pct or pnl_pct >= target_pct:
                self._latch_exit(True)
                return

        if state is None:
            return
        n1, n2, open_px, close = state
        dt = float(self.config.decision_threshold)

        close_long = (
            is_long
            and (
                n1 < n2
                and close < n2
                and self._confidence < dt
            )
        )
        close_short = (
            is_short
            and (
                n1 > n2
                and close > n2
                and self._confidence > dt
            )
        )
        if close_long or close_short:
            self._latch_exit(True)
            return

        if self._has_pending():
            return

        long_cond = (
            not is_long
            and not is_short
            and n1 > n2
            and self._confidence > dt
            and close > n2
            and self._ichimoku.lead1 > self._ichimoku.lead2
            and open_px < close
            and self._macd.macd > self._macd.signal
        )
        short_cond = (
            not is_long
            and not is_short
            and n1 < n2
            and self._confidence < dt
            and close < n2
            and self._ichimoku.lead1 < self._ichimoku.lead2
            and open_px > close
            and self._macd.macd < self._macd.signal
        )
        if long_cond:
            self._enter(OrderSide.BUY, close)
        elif short_cond:
            self._enter(OrderSide.SELL, close)

    def _advance_daily(self, bar: Bar) -> None:
        close = bar.close.as_double()
        if self._daily_close is not None:
            self._prev_daily_close = self._daily_close
        self._daily_close = close
        if self._prev_daily_close is not None and self._prev_daily_close > 0.0:
            self._confidence = (close - self._prev_daily_close) / self._prev_daily_close

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        prev_close = self._prev_close if self._prev_close is not None else close
        n1, n2 = self._hull.update(close, prev_close)
        self._ichimoku.update(high, low)
        self._macd.update(close)
        self._prev_close = close
        if n1 is None or n2 is None or not self._ichimoku.initialized or not self._macd.initialized:
            return None
        if not trade:
            return n1, n2, open_px, close
        return n1, n2, open_px, close

    def _open_profit_pct(self, mark: float, *, is_long: bool) -> float | None:
        """Open profit vs the recorded entry; rebuilt from ``avg_px_open`` after a restart.

        Returns None when the position has no usable strategy record (close it).
        """
        entry = self._entry_price
        if entry <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                return None
            entry = float(positions[0].avg_px_open)
            self._entry_price = entry
        if is_long:
            return (mark - entry) / entry
        return (entry - mark) / entry

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._entry_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._entry_price = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._entry_price = 0.0
        self._exit_pending = False

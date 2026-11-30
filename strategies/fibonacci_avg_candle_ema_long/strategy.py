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

STRATEGY_SLUG = "fibonacci-avg-candle-ema-long"

_FIB_OFFSETS = (0, 1, 2, 3, 5, 8, 13, 21, 34, 55)
_EMA_PERIODS = (1, 2, 3, 5, 8, 13, 21, 34, 55)


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class FibonacciAvgCandleEmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4
    warmup_days: PositiveInt = 90


class FibonacciAvgCandleEmaLong(Strategy):
    """Fibonacci-weighted average candle with composite EMA filter, long-only.

    FMZ index 3447 (Fibonacci-Average-Candle-with-Moving-Average-Strategy-for-Quantitative-Trading.md).
    Average OHLC uses offsets ``0,1,2,3,5,8,13,21,34,55``; nine EMAs on average
    close form ``avg_ema``. Long on bullish average-candle pattern with
    ``avg_close > avg_ema``; close on bearish pattern with ``avg_close < avg_ema``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot at the bar
    close. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a signal bar low breaches the percentage below the actual
    average fill, then latches (cancel open orders, keep closing) until flat with
    nothing pending. A net position without a strategy position record (e.g.
    after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct and exit latch.
    Changelog 2026-08-14: initial port; regular OHLC bars (not Heikin-Ashi).
    """

    def __init__(self, config: FibonacciAvgCandleEmaLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_offset = max(_FIB_OFFSETS) + 1
        self._opens: deque[float] = deque(maxlen=max_offset)
        self._highs: deque[float] = deque(maxlen=max_offset)
        self._lows: deque[float] = deque(maxlen=max_offset)
        self._closes: deque[float] = deque(maxlen=max_offset)
        self._emas: dict[int, float | None] = {p: None for p in _EMA_PERIODS}
        self._avg_history: deque[tuple[float, float, float, float]] = deque(maxlen=3)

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, exit_sig, _avg_close = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (
            in_position and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            self._run_exit_latch(in_position)
            return
        if long_sig and not in_position:
            # Size at the actual bar close; the average candle is a signal input only.
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    @staticmethod
    def _fib_average(values: deque[float]) -> float | None:
        if len(values) < max(_FIB_OFFSETS) + 1:
            return None
        items = list(values)
        total = sum(items[-1 - offset] for offset in _FIB_OFFSETS)
        return total / len(_FIB_OFFSETS)

    def _advance(self, bar: Bar, *, trade: bool):
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._opens.append(open_px)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        avg_open = self._fib_average(self._opens)
        avg_high = self._fib_average(self._highs)
        avg_low = self._fib_average(self._lows)
        avg_close = self._fib_average(self._closes)
        if avg_close is None or avg_open is None or avg_high is None or avg_low is None:
            return None

        for period in _EMA_PERIODS:
            self._emas[period] = _ema_next(self._emas[period], avg_close, period)
        if any(self._emas[p] is None for p in _EMA_PERIODS):
            return None
        avg_ema = sum(float(self._emas[p]) for p in _EMA_PERIODS) / len(_EMA_PERIODS)

        history = list(self._avg_history)
        self._avg_history.append((avg_open, avg_high, avg_low, avg_close))
        if len(history) < 2:
            return None

        o1, h1, l1, c1 = history[-1]
        o2, h2, l2, c2 = history[-2]
        long_pattern = (
            avg_open < avg_close
            and avg_close > c1
            and avg_high > h1
            and c1 > c2
            and h1 > h2
        )
        exit_pattern = (
            avg_open > avg_close
            and avg_close < c1
            and avg_low < l1
            and c1 < c2
            and l1 < l2
        )
        if not trade:
            return None
        long_sig = long_pattern and avg_close > avg_ema
        exit_sig = exit_pattern and avg_close < avg_ema
        return long_sig, exit_sig, avg_close

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; fail closed without a position record."""
        if not is_long:
            return True  # long-only strategy: any short net position is closed
        entry = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._emas = {p: None for p in _EMA_PERIODS}
        self._avg_history.clear()
        self._exit_pending = False

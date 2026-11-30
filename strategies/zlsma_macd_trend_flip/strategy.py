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


STRATEGY_SLUG = "zlsma-macd-trend-flip"


def _linreg(values: deque[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    xs = list(range(n))
    y_mean = sum(values) / n
    x_mean = sum(xs) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0.0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


class _Zlsma:
    def __init__(self, length: int) -> None:
        self._src: deque[float] = deque(maxlen=length)
        self._lsma: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self._prev: float | None = None

    def update(self, src: float) -> float | None:
        prev = self.value
        self._src.append(src)
        if len(self._src) < self._src.maxlen:
            self._prev = prev
            return None
        lsma = _linreg(self._src)
        if lsma is None:
            self._prev = prev
            return None
        self._lsma.append(lsma)
        if len(self._lsma) < self._lsma.maxlen:
            self._prev = prev
            return None
        lsma2 = _linreg(self._lsma)
        if lsma2 is None:
            self._prev = prev
            return None
        self.value = lsma + (lsma - lsma2)
        self._prev = prev
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._src.clear()
        self._lsma.clear()
        self.value = None
        self._prev = None


class _MacdSmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = SimpleMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = 0.0
        self.signal = 0.0


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class ZlsmaMacdTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zlsma_fast_length: PositiveInt = 32
    zlsma_slow_length: PositiveInt = 400
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ZlsmaMacdTrendFlip(Strategy):
    """Dual ZLSMA slope filter with MACD SMA-signal cross entries and ZLSMA/close exits.

    FMZ index 3220 — Trend-Following-Strategy-Based-on-Moving-Average-and-MACD.md.
    Long when fast ZLSMA is below slow while both slopes rise and MACD crosses its
    SMA signal with MACD >= signal; short is the mirror. Exits on ZLSMA crossing
    close. Pine ``macd_color == lime`` on both sides is preserved. Source ``period: 1m``
    → ``1-MINUTE-LAST-EXTERNAL``. Managed capital-fraction sizing replaces Pine sizing.

    Changelog 2026-08-13: ZLSMA waits for full ``length`` windows before
    ``ta.linreg`` (partial-window lsma polluted slow ZLSMA).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. A ``stop_loss_pct`` stop from the actual average fill
    (``avg_px_open``) is checked on completed bars; it cancels open orders and closes
    reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: ZlsmaMacdTrendFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.zlsma_fast_length >= config.zlsma_slow_length:
            raise ValueError("zlsma_fast_length must be less than zlsma_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._zlsma = _Zlsma(int(config.zlsma_fast_length))
        self._zlsma_slow = _Zlsma(int(config.zlsma_slow_length))
        self._macd = _MacdSmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._prev_zlsma_close: float | None = None
        self._prev_close: float | None = None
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
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar.close.as_double(), trade=True)
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        long_sig, short_sig, long_exit, short_exit = state
        close = bar.close.as_double()
        long_open = is_long and not long_exit
        short_open = is_short and not short_exit
        entry: tuple[OrderSide, float] | None = None
        if long_sig and not long_open:
            entry = (OrderSide.BUY, close)
        elif short_sig and not short_open:
            entry = (OrderSide.SELL, close)
        if in_position and (entry is not None or not (long_open or short_open)):
            # Close reduce-only first; a new side opens only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        prev_zlsma_close = self._prev_zlsma_close
        prev_close = self._prev_close
        zlsma_prev = self._zlsma._prev
        zlsma_slow_prev = self._zlsma_slow._prev
        self._zlsma.update(close)
        self._zlsma_slow.update(close)
        self._macd.update(close)
        if (
            not self._zlsma.initialized
            or not self._zlsma_slow.initialized
            or not self._macd.initialized
            or zlsma_prev is None
            or zlsma_slow_prev is None
            or prev_close is None
            or prev_zlsma_close is None
        ):
            if self._macd.initialized:
                self._prev_macd = self._macd.line
                self._prev_signal = self._macd.signal
            if self._zlsma.initialized:
                self._prev_zlsma_close = self._zlsma.value
            self._prev_close = close
            return None

        zlsma = self._zlsma.value
        zlsma_slow = self._zlsma_slow.value
        assert zlsma is not None and zlsma_slow is not None
        macd = self._macd.line
        signal = self._macd.signal
        macd_cross = crossed_over(prev_macd, prev_signal, macd, signal) or crossed_under(
            prev_macd, prev_signal, macd, signal
        )
        macd_above = macd >= signal
        long_sig = (
            zlsma < zlsma_slow
            and zlsma_slow < zlsma_slow_prev
            and zlsma > zlsma_prev
            and macd_cross
            and macd_above
        )
        short_sig = (
            zlsma > zlsma_slow
            and zlsma_slow > zlsma_slow_prev
            and zlsma < zlsma_prev
            and macd_cross
            and macd_above
        )
        long_exit = crossed_under(prev_zlsma_close, prev_close, zlsma, close)
        short_exit = crossed_over(prev_zlsma_close, prev_close, zlsma, close)
        self._prev_macd = macd
        self._prev_signal = signal
        self._prev_zlsma_close = zlsma
        self._prev_close = close
        return long_sig, short_sig, long_exit, short_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._zlsma.reset()
        self._zlsma_slow.reset()
        self._macd.reset()
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._prev_zlsma_close = None
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None

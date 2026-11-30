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

STRATEGY_SLUG = "zigzag-harmonic-fib"


def _pattern_ratios(x: float, a: float, b: float, c: float, d: float) -> tuple[float, float, float, float]:
    xa = abs(x - a) or 1e-12
    ab = abs(a - b) or 1e-12
    bc = abs(b - c) or 1e-12
    return abs(b - a) / xa, abs(a - d) / xa, abs(b - c) / ab, abs(c - d) / bc


def _is_bat(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.382 <= xab <= 0.5 and 0.382 <= abc <= 0.886 and 1.618 <= bcd <= 2.618
    ok = ok and xad <= 0.618 and xad <= 1.0
    return ok and (d < c if mode == 1 else d > c)


def _is_anti_bat(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.500 <= xab <= 0.886 and 1.000 <= abc <= 2.618 and 1.618 <= bcd <= 2.618
    ok = ok and 0.886 <= xad <= 1.000
    return ok and (d < c if mode == 1 else d > c)


def _is_alt_bat(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = xab <= 0.382 and 0.382 <= abc <= 0.886 and 2.0 <= bcd <= 3.618 and xad <= 1.13
    return ok and (d < c if mode == 1 else d > c)


def _is_butterfly(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = xab <= 0.786 and 0.382 <= abc <= 0.886 and 1.618 <= bcd <= 2.618
    ok = ok and 1.27 <= xad <= 1.618
    return ok and (d < c if mode == 1 else d > c)


def _is_anti_butterfly(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.236 <= xab <= 0.886 and 1.130 <= abc <= 2.618 and 1.000 <= bcd <= 1.382
    ok = ok and 0.500 <= xad <= 0.886
    return ok and (d < c if mode == 1 else d > c)


def _is_abcd(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.382 <= abc <= 0.886 and 1.13 <= bcd <= 2.618
    return ok and (d < c if mode == 1 else d > c)


def _is_gartley(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.5 <= xab <= 0.618 and 0.382 <= abc <= 0.886 and 1.13 <= bcd <= 2.618
    ok = ok and 0.75 <= xad <= 0.875
    return ok and (d < c if mode == 1 else d > c)


def _is_anti_gartley(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.500 <= xab <= 0.886 and 1.000 <= abc <= 2.618 and 1.500 <= bcd <= 5.000
    ok = ok and 1.000 <= xad <= 5.000
    return ok and (d < c if mode == 1 else d > c)


def _is_crab(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.500 <= xab <= 0.875 and 0.382 <= abc <= 0.886 and 2.000 <= bcd <= 5.000
    ok = ok and 1.382 <= xad <= 5.000
    return ok and (d < c if mode == 1 else d > c)


def _is_anti_crab(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.250 <= xab <= 0.500 and 1.130 <= abc <= 2.618 and 1.618 <= bcd <= 2.618
    ok = ok and 0.500 <= xad <= 0.750
    return ok and (d < c if mode == 1 else d > c)


def _is_shark(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.500 <= xab <= 0.875 and 1.130 <= abc <= 1.618 and 1.270 <= bcd <= 2.240
    ok = ok and 0.886 <= xad <= 1.130
    return ok and (d < c if mode == 1 else d > c)


def _is_anti_shark(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.382 <= xab <= 0.875 and 0.500 <= abc <= 1.000 and 1.250 <= bcd <= 2.618
    ok = ok and 0.500 <= xad <= 1.250
    return ok and (d < c if mode == 1 else d > c)


def _is_5o(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 1.13 <= xab <= 1.618 and 1.618 <= abc <= 2.24 and 0.5 <= bcd <= 0.625
    ok = ok and 0.0 <= xad <= 0.236
    return ok and (d < c if mode == 1 else d > c)


def _is_wolf(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 1.27 <= xab <= 1.618 and 0 <= abc <= 5 and 1.27 <= bcd <= 1.618 and 0.0 <= xad <= 5
    return ok and (d < c if mode == 1 else d > c)


def _is_hns(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 2.0 <= xab <= 10 and 0.90 <= abc <= 1.1 and 0.236 <= bcd <= 0.88 and 0.90 <= xad <= 1.1
    return ok and (d < c if mode == 1 else d > c)


def _is_con_tria(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 0.382 <= xab <= 0.618 and 0.382 <= abc <= 0.618 and 0.382 <= bcd <= 0.618
    ok = ok and 0.236 <= xad <= 0.764
    return ok and (d < c if mode == 1 else d > c)


def _is_exp_tria(mode: int, xab: float, abc: float, bcd: float, xad: float, d: float, c: float) -> bool:
    ok = 1.236 <= xab <= 1.618 and 1.000 <= abc <= 1.618 and 1.236 <= bcd <= 2.000
    ok = ok and 2.000 <= xad <= 2.236
    return ok and (d < c if mode == 1 else d > c)


def _matches_mode(mode: int, x: float, a: float, b: float, c: float, d: float) -> bool:
    xab, xad, abc, bcd = _pattern_ratios(x, a, b, c, d)
    checks = (
        _is_abcd,
        _is_bat,
        _is_alt_bat,
        _is_butterfly,
        _is_gartley,
        _is_crab,
        _is_shark,
        _is_5o,
        _is_wolf,
        _is_hns,
        _is_con_tria,
        _is_exp_tria,
        _is_anti_bat,
        _is_anti_butterfly,
        _is_anti_gartley,
        _is_anti_crab,
        _is_anti_shark,
    )
    return any(fn(mode, xab, abc, bcd, xad, d, c) for fn in checks)


class ZigzagHarmonicFibConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_fib_rate: float = 0.382
    take_profit_fib_rate: float = 0.618
    stop_loss_fib_rate: float = -0.618
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 20


class ZigzagHarmonicFib(Strategy):
    """Harmonic ZigZag pattern entries with Fibonacci TP/SL.

    FMZ index 2952 — 基于ZigZag的多种形态识别短线交易策略ZigZag-Pattern-Recognition-Short-term-Trading-Strategy.md.
    Candle-color ZigZag pivots, 13 harmonic pattern families (bull/bear), entry when close
    crosses the CD-leg Fib window (default 0.382), exit on 0.618 TP or -0.618 SL measured on
    the CD range. Heikin-Ashi and alternate timeframe ``request.security`` feeds are replaced
    by ordinary bar OHLC on the configured bar type.

    2026-08-12: Fix Pine ``highest(2)``/``lowest(2)`` to include the current bar; allow
    same-bar re-entry after Fib TP/SL close (no early return).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. Fib TP/SL
    exits and reversals close reduce-only first; a same-bar entry opens only once
    flat with no working orders. Because the Fib levels move with every new pivot,
    a ``stop_loss_pct`` loss exit (not in the source) from the actual average fill
    is checked on completed bars; it cancels orders and latches reduce-only closes
    until actually flat.
    """

    def __init__(self, config: ZigzagHarmonicFibConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._direction = 0
        self._prev_is_up: bool | None = None
        self._prev_is_down: bool | None = None
        self._highs2: deque[float] = deque(maxlen=2)
        self._lows2: deque[float] = deque(maxlen=2)
        self._pivots: deque[float] = deque(maxlen=5)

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
            self._update_pivots(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update_pivots(bar)
        # A staged entry that could not open before the next bar is stale.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._exit_pending or self._pct_stop_due(is_long, is_short, high, low):
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending() or len(self._pivots) < 5:
            return
        signals = self._fib_signals(bar)
        if signals is None:
            return
        bull_entry, bear_entry, exit_long, exit_short = signals
        close = bar.close.as_double()
        position_open = is_long or is_short
        close_sent = False

        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            close_sent = True
            is_long = False

        if is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            close_sent = True
            is_short = False

        if bull_entry and not is_long:
            self._open_or_stage(
                OrderSide.BUY, close, position_open=position_open, close_sent=close_sent,
            )
        elif bear_entry and not is_short:
            self._open_or_stage(
                OrderSide.SELL, close, position_open=position_open, close_sent=close_sent,
            )

    def _fib_signals(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        """Return bull entry, bear entry, long Fib exit and short Fib exit flags."""
        d, c, b, a, x = list(self._pivots)
        fib_range = abs(d - c)
        if fib_range <= 0.0:
            return None

        def fib_level(rate: float) -> float:
            if d > c:
                return d - fib_range * rate
            return d + fib_range * rate

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        entry_level = fib_level(float(self.config.entry_fib_rate))
        tp_level = fib_level(float(self.config.take_profit_fib_rate))
        sl_level = fib_level(float(self.config.stop_loss_fib_rate))

        bull = _matches_mode(1, x, a, b, c, d)
        bear = _matches_mode(-1, x, a, b, c, d)
        exit_long = high >= tp_level or low <= sl_level
        exit_short = low <= tp_level or high >= sl_level
        return (
            bull and close <= entry_level,
            bear and close >= entry_level,
            exit_long,
            exit_short,
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _pct_stop_due(self, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        """Added loss exit: completed bar beyond stop_loss_pct from the actual average fill.

        A position without a usable average fill (e.g. after a restart) fails closed.
        """
        if not (is_long or is_short):
            return False
        average = self._average_entry()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _update_pivots(self, bar: Bar) -> bool:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_up = close >= open_
        is_down = close <= open_
        pivot_added = False

        # Append first so maxlen=2 matches Pine highest(2)/lowest(2) (includes current bar).
        self._highs2.append(high)
        self._lows2.append(low)

        if self._prev_is_up is not None and self._prev_is_down is not None:
            old_direction = self._direction
            if self._prev_is_up and is_down:
                self._direction = -1
            elif self._prev_is_down and is_up:
                self._direction = 1
            if self._prev_is_up and is_down and old_direction != -1 and len(self._highs2) >= 2:
                pivot = max(self._highs2)
                self._pivots.appendleft(pivot)
                pivot_added = True
            elif self._prev_is_down and is_up and old_direction != 1 and len(self._lows2) >= 2:
                pivot = min(self._lows2)
                self._pivots.appendleft(pivot)
                pivot_added = True

        self._prev_is_up = is_up
        self._prev_is_down = is_down
        return pivot_added

    # ------------------------------------------------------------ order state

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

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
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
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._open(*pending)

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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._direction = 0
        self._prev_is_up = None
        self._prev_is_down = None
        self._highs2.clear()
        self._lows2.clear()
        self._pivots.clear()
        self._pending_entry = None
        self._exit_pending = False

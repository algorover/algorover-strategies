from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-uo-alligator-short-reversal"


def _smma(prev: float | None, value: float, length: int, seed_sum: float, seed_count: int) -> tuple[float | None, float, int]:
    if prev is not None:
        return prev * (length - 1) / length + value / length, seed_sum, seed_count
    seed_sum += value
    seed_count += 1
    if seed_count < length:
        return None, seed_sum, seed_count
    return seed_sum / length, 0.0, 0


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._prev: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self._prev is None:
            self._prev = value
            return None
        delta = value - self._prev
        self._prev = value
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None:
            self._seed.append((gain, loss))
            if len(self._seed) < self._period:
                return None
            self._avg_gain = sum(g for g, _ in self._seed) / self._period
            self._avg_loss = sum(l for _, l in self._seed) / self._period
        else:
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period
        if self._avg_loss == 0.0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._prev = None
        self._avg_gain = None
        self._avg_loss = None
        self._seed.clear()


class RsiUoAlligatorShortReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    uo_length1: PositiveInt = 5
    uo_length2: PositiveInt = 10
    uo_length3: PositiveInt = 15
    rsi_uo_length: PositiveInt = 5
    sell_line: PositiveFloat = 60.0
    cover_line: PositiveFloat = 75.0
    partial_exit_line: PositiveFloat = 30.0
    alligator_fast: PositiveInt = 10
    alligator_mid: PositiveInt = 20
    alligator_slow: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiUoAlligatorShortReversal(Strategy):
    """Short-only RSI-of-UO reversal with Williams Alligator filter.

    FMZ index 4850 (海龟交易RSI指标短线策略RSI-Oscillator-Turtle-Trading-Short-term-Strategy.md).
    Enter short when Alligator lines are stacked down (10/20/50 SMMA on hl2), close is below
    the mid jaw, and RSI(UO) crosses under 60. Partial exit one-third on RSI(UO) cross above
    30 while underwater; full cover on cross above 75. Pine risk-based qty replaced by
    managed capital-fraction sizing. Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``) replaces
    the balance-based ``notional_fraction``; an added ``stop_loss_pct`` from the average
    fill latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiUoAlligatorShortReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        l1, l2, l3 = int(config.uo_length1), int(config.uo_length2), int(config.uo_length3)
        self._bp_hist1: deque[float] = deque(maxlen=l1)
        self._tr_hist1: deque[float] = deque(maxlen=l1)
        self._bp_hist2: deque[float] = deque(maxlen=l2)
        self._tr_hist2: deque[float] = deque(maxlen=l2)
        self._bp_hist3: deque[float] = deque(maxlen=l3)
        self._tr_hist3: deque[float] = deque(maxlen=l3)
        self._rsi_uo = _WilderRsi(int(config.rsi_uo_length))
        self._prev_close: float | None = None
        self._prev_rsi_uo: float | None = None
        self._alligator_fast: float | None = None
        self._alligator_mid: float | None = None
        self._alligator_slow: float | None = None
        self._fast_seed_sum = 0.0
        self._fast_seed_count = 0
        self._mid_seed_sum = 0.0
        self._mid_seed_count = 0
        self._slow_seed_sum = 0.0
        self._slow_seed_count = 0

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
        state = self._advance(bar, trade=True)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_short or self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or (in_position and self._stop_hit(bar, short=is_short)):
            self._latch_exit(in_position)
            return
        if state is None:
            return
        close = bar.close.as_double()
        if is_short:
            pos = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            avg_px = float(pos[0].avg_px_open) if pos else close
            if state["partial_cover"] and close < avg_px:
                self._reduce_short(1.0 / 3.0)
                return
            if state["full_cover"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if not is_short and state["short_entry"]:
            self._enter_short(close)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2 = (high + low) / 2.0
        prev_close = self._prev_close if self._prev_close is not None else close
        prev_rsi_uo = self._prev_rsi_uo
        high_ = max(high, prev_close)
        low_ = min(low, prev_close)
        bp = close - low_
        tr = high_ - low_
        self._bp_hist1.append(bp)
        self._tr_hist1.append(tr)
        self._bp_hist2.append(bp)
        self._tr_hist2.append(tr)
        self._bp_hist3.append(bp)
        self._tr_hist3.append(tr)
        self._alligator_fast, self._fast_seed_sum, self._fast_seed_count = _smma(
            self._alligator_fast,
            hl2,
            int(self.config.alligator_fast),
            self._fast_seed_sum,
            self._fast_seed_count,
        )
        self._alligator_mid, self._mid_seed_sum, self._mid_seed_count = _smma(
            self._alligator_mid,
            hl2,
            int(self.config.alligator_mid),
            self._mid_seed_sum,
            self._mid_seed_count,
        )
        self._alligator_slow, self._slow_seed_sum, self._slow_seed_count = _smma(
            self._alligator_slow,
            hl2,
            int(self.config.alligator_slow),
            self._slow_seed_sum,
            self._slow_seed_count,
        )
        l1, l2, l3 = int(self.config.uo_length1), int(self.config.uo_length2), int(self.config.uo_length3)
        if (
            len(self._bp_hist1) < l1
            or len(self._bp_hist2) < l2
            or len(self._bp_hist3) < l3
            or self._alligator_fast is None
            or self._alligator_mid is None
            or self._alligator_slow is None
        ):
            self._prev_close = close
            return None
        avg1 = sum(self._bp_hist1) / sum(self._tr_hist1) if sum(self._tr_hist1) > 0 else 0.0
        avg2 = sum(self._bp_hist2) / sum(self._tr_hist2) if sum(self._tr_hist2) > 0 else 0.0
        avg3 = sum(self._bp_hist3) / sum(self._tr_hist3) if sum(self._tr_hist3) > 0 else 0.0
        uo = 100.0 * (4.0 * avg1 + 2.0 * avg2 + avg3) / 7.0
        rsi_uo = self._rsi_uo.update(uo)
        short_entry = False
        partial_cover = False
        full_cover = False
        if rsi_uo is not None and prev_rsi_uo is not None:
            sell_line = float(self.config.sell_line)
            partial_line = float(self.config.partial_exit_line)
            cover_line = float(self.config.cover_line)
            short_entry = (
                self._alligator_fast <= self._alligator_mid
                and self._alligator_mid < self._alligator_slow
                and close < self._alligator_mid
                and _crossed_under(prev_rsi_uo, sell_line, rsi_uo, sell_line)
            )
            partial_cover = _crossed_over(prev_rsi_uo, partial_line, rsi_uo, partial_line)
            full_cover = _crossed_over(prev_rsi_uo, cover_line, rsi_uo, cover_line)
        if rsi_uo is not None:
            self._prev_rsi_uo = rsi_uo
        self._prev_close = close
        if rsi_uo is None:
            return None
        return {
            "short_entry": short_entry,
            "partial_cover": partial_cover,
            "full_cover": full_cover,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, bar: Bar, *, short: bool) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not short or not positions:
            # A net position this short-only strategy has no record of is closed, never held.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return bar.high.as_double() * 100.0 >= entry * (100.0 + float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _enter_short(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _reduce_short(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        raw = abs(pos.quantity.as_double()) * fraction
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
                reduce_only=True,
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

    def on_reset(self) -> None:
        self._bp_hist1.clear()
        self._tr_hist1.clear()
        self._bp_hist2.clear()
        self._tr_hist2.clear()
        self._bp_hist3.clear()
        self._tr_hist3.clear()
        self._rsi_uo.reset()
        self._prev_close = None
        self._prev_rsi_uo = None
        self._alligator_fast = None
        self._alligator_mid = None
        self._alligator_slow = None
        self._fast_seed_sum = 0.0
        self._fast_seed_count = 0
        self._mid_seed_sum = 0.0
        self._mid_seed_count = 0
        self._slow_seed_sum = 0.0
        self._slow_seed_count = 0
        self._exit_pending = False

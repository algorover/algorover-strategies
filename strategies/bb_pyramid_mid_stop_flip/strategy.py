from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbPyramidMidStopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    max_legs: PositiveInt = 4
    warmup_days: PositiveInt = 90


class BbPyramidMidStopFlip(Strategy):
    """BB lower/upper cross entries with band-diff pyramid adds and mid-band stop.

    FMZ index 4507 (布林带金叉死叉策略Bollinger-Break-Out-Strategy-with-Pyramiding.md).
    Long on ``crossover(close, lower)``; short on ``crossunder(close, upper)``.
    First fill snapshots ``upper[1]`` / ``lower[1]`` as ``saved_ph`` / ``saved_pl``.
    Adds (max 4) when the same cross fires and ``close[1]`` or ``close[2]`` is
    beyond the 0.5-diff add level. ``strategy.exit`` limit is avg ± 0.5*diff;
    stop is avg ∓ 1*diff, replaced by the middle band only on the middle-cross
    bar (Pine ``if crossover`` / ``else`` each bar). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine per-leg equity sizing is replaced by managed
    ``order_fraction`` with a bounded four-leg exposure envelope. Review
    2026-08-19: Pine gates initial entry on
    ``opentrades==0`` (no opposite-band flip); bar order is entry then exit.
    """

    def __init__(self, config: BbPyramidMidStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.max_legs > 4:
            raise ValueError("max_legs must be <= 4")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_middle: float | None = None
        self._saved_ph = 0.0
        self._saved_pl = 0.0
        self._legs = 0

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
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        state = self._advance(bar, trade=True)
        long_cond, short_cond, mid_up, mid_dn, close, upper, lower, middle = state
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._has_pending():
            return

        close_1, close_2 = self._prior_closes()
        avg = self._avg_px()
        if long_cond:
            if self._legs == 0 and not is_long and not is_short:
                if self._enter(OrderSide.BUY, close):
                    self._saved_ph = prev_upper if prev_upper is not None else upper
                    self._legs = 1
            elif (
                is_long
                and 0 < self._legs < int(self.config.max_legs)
                and avg is not None
                and close_1 is not None
                and close_2 is not None
            ):
                long_avgdown = avg - 0.5 * (self._saved_ph - avg)
                if close_1 < long_avgdown or close_2 < long_avgdown:
                    if self._enter(OrderSide.BUY, close):
                        self._legs += 1

        if short_cond:
            if self._legs == 0 and not is_short and not is_long:
                if self._enter(OrderSide.SELL, close):
                    self._saved_pl = prev_lower if prev_lower is not None else lower
                    self._legs = 1
            elif (
                is_short
                and 0 < self._legs < int(self.config.max_legs)
                and avg is not None
                and close_1 is not None
                and close_2 is not None
            ):
                short_avgup = avg - 0.5 * (self._saved_pl - avg)
                if close_1 > short_avgup or close_2 > short_avgup:
                    if self._enter(OrderSide.SELL, close):
                        self._legs += 1

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._exit_hit(is_long=is_long, mid_cross=mid_up if is_long else mid_dn, high=high, low=low, middle=middle):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._legs = 0
                self._saved_ph = 0.0
                self._saved_pl = 0.0

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, float, float, float, float]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_middle = self._prev_middle
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            self._prev_close = close
            return False, False, False, False, close, 0.0, 0.0, 0.0
        middle, upper, lower = bands
        long_cond = short_cond = mid_up = mid_dn = False
        if prev_close is not None and prev_upper is not None and prev_lower is not None:
            long_cond = _crossed_over(prev_close, prev_lower, close, lower)
            short_cond = _crossed_under(prev_close, prev_upper, close, upper)
        if prev_close is not None and prev_middle is not None:
            mid_up = _crossed_over(prev_close, prev_middle, close, middle)
            mid_dn = _crossed_under(prev_close, prev_middle, close, middle)
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_middle = middle
        if not trade:
            return False, False, False, False, close, upper, lower, middle
        return long_cond, short_cond, mid_up, mid_dn, close, upper, lower, middle

    def _prior_closes(self) -> tuple[float | None, float | None]:
        closes = list(self._closes)
        close_1 = closes[-2] if len(closes) >= 2 else None
        close_2 = closes[-3] if len(closes) >= 3 else None
        return close_1, close_2

    def _exit_hit(
        self,
        *,
        is_long: bool,
        mid_cross: bool,
        high: float,
        low: float,
        middle: float,
    ) -> bool:
        avg = self._avg_px()
        if avg is None or avg <= 0.0:
            return False
        if is_long:
            diff = self._saved_ph - avg
            profit = avg + 0.5 * diff
            stop = middle if mid_cross else avg - diff
            return high >= profit or low <= stop
        diff = self._saved_pl - avg
        profit = avg + 0.5 * diff
        stop = middle if mid_cross else avg - diff
        return low <= profit or high >= stop

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-pyramid-mid-stop-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-pyramid-mid-stop-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_middle = None
        self._saved_ph = 0.0
        self._saved_pl = 0.0
        self._legs = 0

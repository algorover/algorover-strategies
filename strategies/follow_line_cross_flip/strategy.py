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

STRATEGY_SLUG = "follow-line-cross-flip"


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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


class _FollowLineTracker:
    def __init__(
        self,
        bb_length: int,
        bb_mult: float,
        atr_length: int,
        use_atr_filter: bool,
    ) -> None:
        self._bb_length = bb_length
        self._bb_mult = bb_mult
        self._use_atr_filter = use_atr_filter
        self._closes: deque[float] = deque(maxlen=bb_length + 2)
        self._atr = _WilderAtr(atr_length)
        self.follow_line: float | None = None
        self.prev_follow_line: float | None = None
        self.trend = 0
        self.prev_trend = 0

    def update(self, high: float, low: float, close: float) -> bool:
        self._closes.append(close)
        atr_val = self._atr.update(high, low, close)
        stdev = _pine_stdev(self._closes, self._bb_length)
        if stdev is None or atr_val is None:
            return False

        basis = sum(list(self._closes)[-self._bb_length:]) / self._bb_length
        dev = self._bb_mult * stdev
        upper = basis + dev
        lower = basis - dev

        if close > upper:
            bb_signal = 1
        elif close < lower:
            bb_signal = -1
        else:
            bb_signal = 0

        temp_follow: float | None = None
        if bb_signal == 1:
            temp_follow = low - atr_val if self._use_atr_filter else low
        elif bb_signal == -1:
            temp_follow = high + atr_val if self._use_atr_filter else high

        prev_line = self.follow_line
        if bb_signal == 1 and temp_follow is not None:
            self.follow_line = temp_follow if prev_line is None else max(temp_follow, prev_line)
        elif bb_signal == -1 and temp_follow is not None:
            self.follow_line = temp_follow if prev_line is None else min(temp_follow, prev_line)
        elif prev_line is not None:
            self.follow_line = prev_line

        self.prev_follow_line = prev_line
        self.prev_trend = self.trend

        line = self.follow_line
        prev = self.prev_follow_line
        if line is not None and prev is not None:
            if line > prev:
                self.trend = 1
            elif line < prev:
                self.trend = -1
            else:
                self.trend = self.prev_trend
        elif line is not None and prev is None:
            self.trend = bb_signal if bb_signal != 0 else 0
        elif line is None:
            self.trend = 0

        return True

    def reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self.follow_line = None
        self.prev_follow_line = None
        self.trend = 0
        self.prev_trend = 0


class FollowLineCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 21
    bb_deviation: PositiveFloat = 1.0
    atr_period: PositiveInt = 5
    use_atr_filter: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class FollowLineCrossFlip(Strategy):
    """BB follow-line trend cross entries on range/hull composite chart.

    FMZ index 5279 (Range-Breakout-Momentum-Tracking-Strategy.md). Pine computes
    range filter and Hull suite for display but entries use Follow Line buy/sell
    crosses only: ``buy = iTrend[1]==-1 and iTrend==1``, ``sell`` mirror; Hull
    exits are commented out. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    flip closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. The added ``stop_loss_pct`` loss
    exit (not in the source) is measured from the actual average fill on
    completed bars; a hit cancels orders and latches reduce-only closes until
    actually flat.
    """

    def __init__(self, config: FollowLineCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._follow = _FollowLineTracker(
            int(config.bb_period),
            float(config.bb_deviation),
            int(config.atr_period),
            bool(config.use_atr_filter),
        )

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
        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        if not self._advance(bar, trade=True) or self._has_pending():
            return

        buy, sell = self._cross_signals()
        close = bar.close.as_double()
        if buy and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif sell and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _cross_signals(self) -> tuple[bool, bool]:
        trend = self._follow.trend
        prev_trend = self._follow.prev_trend
        return prev_trend == -1 and trend == 1, prev_trend == 1 and trend == -1

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        updated = self._follow.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        return updated if trade else False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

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
        self._enter(*pending)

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
        self._follow.reset()
        self._pending_reversal = None
        self._exit_pending = False

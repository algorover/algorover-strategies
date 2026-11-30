from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def avg(a: float, b: float) -> float:
    return (a + b) / 2.0


def detect_signals(
    bars: list[OhlcBar],
    *,
    on_engulfing: bool,
    on_harami: bool,
    on_piercing: bool,
    on_morning_star: bool,
    on_belt_hold: bool,
    on_three_soldiers: bool,
    on_three_stars_south: bool,
    on_stick_sandwich: bool,
    on_meeting_line: bool,
    on_kicking: bool,
    on_ladder_bottom: bool,
) -> tuple[bool, bool]:
    if len(bars) < 5:
        return False, False

    def o(i: int) -> float:
        return bars[-(i + 1)].open

    def h(i: int) -> float:
        return bars[-(i + 1)].high

    def l(i: int) -> float:
        return bars[-(i + 1)].low

    def c(i: int) -> float:
        return bars[-(i + 1)].close

    bullish_engulfing = (
        on_engulfing
        and h(0) > h(1)
        and l(0) < l(1)
        and o(0) < o(1)
        and c(0) > c(1)
        and c(0) > o(0)
        and c(1) < c(2)
        and c(0) > o(1)
    )
    bearish_engulfing = (
        on_engulfing
        and h(0) > h(1)
        and l(0) < l(1)
        and o(0) > o(1)
        and c(0) < c(1)
        and c(0) < o(0)
        and c(1) > c(2)
        and c(0) < o(1)
    )
    bullish_harami = (
        on_harami
        and o(1) > c(1)
        and c(1) < c(2)
        and o(0) > c(1)
        and o(0) < o(1)
        and c(0) > c(1)
        and c(0) < o(1)
        and h(0) < h(1)
        and l(0) > l(1)
        and c(0) >= o(0)
    )
    bearish_harami = (
        on_harami
        and o(1) < c(1)
        and c(1) > c(2)
        and o(0) < c(1)
        and o(0) > o(1)
        and c(0) < c(1)
        and c(0) > o(1)
        and h(0) < h(1)
        and l(0) > l(1)
        and c(0) <= o(0)
    )
    piercing_line = (
        on_piercing
        and c(2) > c(1)
        and o(0) < l(1)
        and c(0) > avg(o(1), c(1))
        and c(0) < o(1)
    )
    dark_cloud_cover = (
        on_piercing
        and c(2) < c(1)
        and o(0) > h(1)
        and c(0) < avg(o(1), c(1))
        and c(0) > o(1)
    )
    morning_star = (
        on_morning_star
        and c(3) > c(2)
        and c(2) < o(2)
        and o(1) < c(2)
        and c(1) < c(2)
        and o(0) > o(1)
        and o(0) > c(1)
        and c(0) > c(2)
        and (o(2) - c(2)) > (c(0) - o(0))
    )
    evening_star = (
        on_morning_star
        and c(3) < c(2)
        and c(2) > o(2)
        and o(1) > c(2)
        and c(1) > c(2)
        and o(0) < o(1)
        and o(0) < c(1)
        and c(0) < c(2)
        and (c(2) - o(2)) > (o(0) - c(0))
    )
    bullish_belt_hold = (
        on_belt_hold
        and c(1) < o(1)
        and l(1) > o(0)
        and c(1) > o(0)
        and o(0) == l(0)
        and c(0) > avg(c(0), o(0))
    )
    bearish_belt_hold = (
        on_belt_hold
        and c(1) > o(1)
        and h(1) < o(0)
        and c(1) < o(0)
        and o(0) == h(0)
        and c(0) < avg(c(0), o(0))
    )
    three_white_soldiers = (
        on_three_soldiers
        and c(3) < o(3)
        and o(2) < c(3)
        and c(2) > avg(c(2), o(2))
        and o(1) > o(2)
        and o(1) < c(2)
        and c(1) > avg(c(1), o(1))
        and o(0) > o(1)
        and o(0) < c(1)
        and c(0) > avg(c(0), o(0))
        and h(1) > h(2)
        and h(0) > h(1)
    )
    three_black_crows = (
        on_three_soldiers
        and c(3) > o(3)
        and o(2) > c(3)
        and c(2) < avg(c(2), o(2))
        and o(1) < o(2)
        and o(1) > c(2)
        and c(1) < avg(c(1), o(1))
        and o(0) < o(1)
        and o(0) > c(1)
        and c(0) < avg(c(0), o(0))
        and l(1) < l(2)
        and l(0) < l(1)
    )
    three_stars_in_the_south = (
        on_three_stars_south
        and o(3) > c(3)
        and o(2) > c(2)
        and o(2) == h(2)
        and o(1) > c(1)
        and o(1) < o(2)
        and o(1) > c(2)
        and l(1) > l(2)
        and o(1) == h(1)
        and o(0) > c(0)
        and o(0) < o(1)
        and o(0) > c(1)
        and o(0) == h(0)
        and c(0) == l(0)
        and c(0) >= l(1)
    )
    stick_sandwich = (
        on_stick_sandwich
        and o(2) > c(2)
        and o(1) > c(2)
        and o(1) < c(1)
        and o(0) > c(1)
        and o(0) > c(0)
        and c(0) == c(2)
    )
    bullish_ml = (
        on_meeting_line
        and o(2) > c(2)
        and o(1) > c(1)
        and c(1) == c(0)
        and o(0) < c(0)
        and o(1) >= h(0)
    )
    bearish_ml = (
        on_meeting_line
        and o(2) < c(2)
        and o(1) < c(1)
        and c(1) == c(0)
        and o(0) > c(0)
        and o(1) <= l(0)
    )
    bullish_kicking = (
        on_kicking
        and o(1) > c(1)
        and o(1) == h(1)
        and c(1) == l(1)
        and o(0) > o(1)
        and o(0) == l(0)
        and c(0) == h(0)
        and (c(0) - o(0)) > (o(1) - c(1))
    )
    bearish_kicking = (
        on_kicking
        and o(1) < c(1)
        and o(1) == l(1)
        and c(1) == h(1)
        and o(0) < o(1)
        and o(0) == h(0)
        and c(0) == l(0)
        and (o(0) - c(0)) > (c(1) - o(1))
    )
    ladder_bottom = (
        on_ladder_bottom
        and o(4) > c(4)
        and o(3) > c(3)
        and o(3) < o(4)
        and o(2) > c(2)
        and o(2) < o(3)
        and o(1) > c(1)
        and o(1) < o(2)
        and o(0) < c(0)
        and o(0) > o(1)
        and l(4) > l(3)
        and l(3) > l(2)
        and l(2) > l(1)
    )

    signal_up = any(
        (
            bullish_engulfing,
            bullish_harami,
            piercing_line,
            morning_star,
            bullish_belt_hold,
            three_white_soldiers,
            three_stars_in_the_south,
            stick_sandwich,
            bullish_ml,
            bullish_kicking,
            ladder_bottom,
        ),
    )
    signal_down = any(
        (
            bearish_engulfing,
            bearish_harami,
            dark_cloud_cover,
            evening_star,
            bearish_belt_hold,
            three_black_crows,
            bearish_ml,
            bearish_kicking,
        ),
    )
    return signal_up, signal_down


STRATEGY_SLUG = "multi-candle-pattern-bracket"


class MultiCandlePatternBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_ticks: PositiveInt = 100
    take_profit_ticks: PositiveInt = 1000
    trail_ticks: PositiveInt = 40
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiCandlePatternBracket(Strategy):
    """Multi candlestick pattern entries with tick bracket exits.

    FMZ index 3108 (Candle-Patterns-Trading-Strategy.md). Detects engulfing,
    harami, piercing/dark cloud, stars, belt hold, three soldiers/crows, and
    other listed patterns; bracket SL/TP/trail in ticks. Session filter disabled
    (Pine ``0000-0000``). Chart TF 4h per backtest period.

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the opposite position reduce-only first and opens only once flat with nothing pending.
    The source tick stop/take-profit/trail brackets are kept as the loss exit; when their
    in-memory state is missing (for example after a restart) they are rebuilt from the
    actual average entry price, and a position without a strategy position record is
    closed through the exit latch (cancel open orders, keep closing until flat with nothing
    pending; no entry on that path).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    Changelog 2026-08-13: logic review — pattern/bracket direction matches Pine; no code change.
    """

    def __init__(self, config: MultiCandlePatternBracketConfig) -> None:
        super().__init__(config)
        if config.stop_loss_ticks < 1 or config.trail_ticks < 1 or config.take_profit_ticks < 1:
            raise ValueError("bracket tick distances must be at least 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[OhlcBar] = deque(maxlen=6)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop_price = 0.0
        self._best_price = 0.0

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
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._append_bar(bar)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit(self._is_in_position()):
            return
        if self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long or is_short:
            if not self._restore_brackets(is_long):
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            self._manage_brackets(high, low, is_long, is_short, trade_id)
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        signal_up, signal_down = detect_signals(
            list(self._bars),
            on_engulfing=True,
            on_harami=True,
            on_piercing=True,
            on_morning_star=True,
            on_belt_hold=True,
            on_three_soldiers=True,
            on_three_stars_south=True,
            on_stick_sandwich=True,
            on_meeting_line=True,
            on_kicking=True,
            on_ladder_bottom=True,
        )
        close = bar.close.as_double()

        if signal_up and not is_long:
            self._reverse_to(OrderSide.BUY, close)
        elif signal_down and not is_short:
            self._reverse_to(OrderSide.SELL, close)

    def _restore_brackets(self, is_long: bool) -> bool:
        """Rebuild lost brackets (restart) from the actual average entry; False without a record."""
        if self._entry_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL,
                           float(positions[0].avg_px_open))
        return True

    def _append_bar(self, bar: Bar) -> None:
        self._bars.append(
            OhlcBar(
                open=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            ),
        )

    def _tick(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        tick = self._tick()
        sl = float(self.config.stop_loss_ticks) * tick
        tp = float(self.config.take_profit_ticks) * tick
        trail = float(self.config.trail_ticks) * tick
        self._entry_price = entry
        self._best_price = entry
        if side == OrderSide.BUY:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
            self._trail_stop_price = entry - trail
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp
            self._trail_stop_price = entry + trail

    def _manage_brackets(
        self,
        high: float,
        low: float,
        is_long: bool,
        is_short: bool,
        trade_id: InstrumentId,
    ) -> None:
        tick = self._tick()
        trail = float(self.config.trail_ticks) * tick
        if is_long:
            self._best_price = max(self._best_price, high)
            trail_stop = self._best_price - trail
            self._trail_stop_price = max(self._trail_stop_price, trail_stop)
            if high >= self._take_profit_price or low <= self._stop_price or low <= self._trail_stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
        elif is_short:
            self._best_price = min(self._best_price, low)
            trail_stop = self._best_price + trail
            self._trail_stop_price = min(self._trail_stop_price, trail_stop)
            if low <= self._take_profit_price or high >= self._stop_price or high >= self._trail_stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()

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
        self._set_brackets(side, price)

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop_price = 0.0
        self._best_price = 0.0

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self._clear_brackets()
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._bars.clear()
        self._clear_brackets()

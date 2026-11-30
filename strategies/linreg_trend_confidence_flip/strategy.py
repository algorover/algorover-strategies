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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "linreg-trend-confidence-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class LinregTrendConfidenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 30
    allow_long: bool = True
    allow_short: bool = True
    long_entry: float = 0.25
    long_exit: float = -0.10
    short_entry: float = -0.25
    short_exit: float = -0.05
    stop_loss_pct: PositiveFloat = 0.10
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LinregTrendConfidenceFlip(Strategy):
    """Linear-regression trend confidence crossover long/short with pct stop.

    FMZ index 3635 (Trend-Following-Strategy-Based-on-Trend-Confidence.md).
    Pine ``trend_confidence = (slope/source)/(deviation/source)`` from ``ta.linreg``;
    long on ``crossover(conf, 0.25)`` / close on ``crossunder(conf, -0.10)``; short
    symmetric; ``strategy.exit`` 10% stop on entry. Source backtest ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Date interval inputs omitted (always in interval).

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot (``order_fraction`` of initial capital x
    leverage). A reversal or a same-bar re-entry after a threshold exit closes
    reduce-only first and defers the new side until ``on_position_closed`` proves the
    account flat with no pending orders. The source ``stop_loss_pct`` (fraction of the
    signal close) is kept; after a restart without stop state it is rebuilt from the
    actual average entry price. A stop hit cancels open orders and latches reduce-only
    closing until flat with nothing pending; no entry on that path.

    Changelog 2026-08-17: initial port.
    Changelog 2026-08-17: ``ta.linreg`` offset uses the same window, y at
    ``n-1-offset`` (do not drop the last close).
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop rebuild on restart and exit latch.
    """

    def __init__(self, config: LinregTrendConfidenceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1 (fraction)")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._bar_index = 0
        self._prev_conf: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        stop_hit = False
        if in_position:
            if self._stop_price is None and not self._rebuild_stop(long=is_long):
                stop_hit = True  # net position without a strategy record: do not hold unprotected
            else:
                stop_hit = self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None:
            return
        long_entry, long_exit, short_entry, short_exit = signals
        closing = False

        if is_long and long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long, closing = False, True
        elif is_short and short_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short, closing = False, True

        if long_entry and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                closing = True
            if not is_long:
                self._open(OrderSide.BUY, close, defer=closing)
        elif short_entry and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                closing = True
            if not is_short:
                self._open(OrderSide.SELL, close, defer=closing)

    def _open(self, side: OrderSide, close: float, *, defer: bool) -> None:
        if defer:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            self._arm_brackets(side, close)
            return
        if self._has_pending():
            return
        self._enter(side, close)
        self._arm_brackets(side, close)

    def _arm_brackets(self, side: OrderSide, close: float) -> None:
        if side == OrderSide.BUY:
            self._arm_long_brackets(close)
        else:
            self._arm_short_brackets(close)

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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _rebuild_stop(self, *, long: bool) -> bool:
        """Rebuild a missing stop from the actual average entry; False without a position record."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        if long:
            self._arm_long_brackets(entry)
        else:
            self._arm_short_brackets(entry)
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _linreg(self, offset: int) -> float | None:
        length = int(self.config.length)
        if len(self._closes) < length:
            return None
        closes = list(self._closes)[-length:]
        n = len(closes)
        if n < 2:
            return None
        xs = list(range(n))
        x_mean = sum(xs) / n
        y_mean = sum(closes) / n
        num = sum((xs[i] - x_mean) * (closes[i] - y_mean) for i in range(n))
        den = sum((xs[i] - x_mean) ** 2 for i in range(n))
        if den == 0.0:
            return None
        slope = num / den
        intercept = y_mean - slope * x_mean
        return intercept + slope * (n - 1 - offset)

    def _confidence(self) -> float | None:
        length = int(self.config.length)
        if len(self._closes) < length:
            return None
        linreg = self._linreg(0)
        linreg_p = self._linreg(1)
        if linreg is None or linreg_p is None:
            return None
        x = self._bar_index - 1
        slope = linreg - linreg_p
        intercept = linreg - x * slope
        closes = list(self._closes)[-length:]
        deviation_sum = 0.0
        for i in range(length):
            src = closes[-1 - i]
            expected = slope * (x - i) + intercept
            deviation_sum += (src - expected) ** 2
        deviation = (deviation_sum / length) ** 0.5
        source0 = closes[-1]
        if source0 == 0.0 or deviation == 0.0:
            return None
        slope_perc = slope / source0
        deviation_perc = deviation / source0
        return slope_perc / deviation_perc

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._bar_index += 1
        conf = self._confidence()
        if conf is None:
            return None
        prev = self._prev_conf
        self._prev_conf = conf
        if prev is None or not trade:
            return None
        long_entry = (
            self.config.allow_long
            and crossed_over(prev, float(self.config.long_entry), conf, float(self.config.long_entry))
        )
        long_exit = crossed_under(prev, float(self.config.long_exit), conf, float(self.config.long_exit))
        short_entry = (
            self.config.allow_short
            and crossed_under(prev, float(self.config.short_entry), conf, float(self.config.short_entry))
        )
        short_exit = crossed_over(prev, float(self.config.short_exit), conf, float(self.config.short_exit))
        return long_entry, long_exit, short_entry, short_exit

    def _arm_long_brackets(self, entry: float) -> None:
        pct = float(self.config.stop_loss_pct)
        self._stop_price = entry * (1.0 - pct)
        self._take_profit_price = None

    def _arm_short_brackets(self, entry: float) -> None:
        pct = float(self.config.stop_loss_pct)
        self._stop_price = entry * (1.0 + pct)
        self._take_profit_price = None

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price is None:
            return False
        if long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _clear_brackets(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self._closes.clear()
        self._bar_index = 0
        self._prev_conf = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

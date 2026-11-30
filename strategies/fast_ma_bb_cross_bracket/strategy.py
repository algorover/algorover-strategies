from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fast-ma-bb-cross-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FastMaBbCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 23
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.005
    trailing_stop_pct: PositiveFloat = 0.005
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FastMaBbCrossBracket(Strategy):
    """Fast SMA / Bollinger cross entries with percent brackets and bar trailing stop.

    FMZ index 4938 (JiaYiBing-Quantitative-Trend-Momentum-Trading-Strategy.md). Executable
    Pine: long when ``crossover(close, fastMA)`` and ``close > upperBB``; short when
    ``crossunder(close, fastMA)`` and ``close < lowerBB``; entries only when flat. Unused
    ``trendPeriod`` / ``momentumPeriod`` / ``slowMA`` inputs omitted. ``beast_mode`` default
    false. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position, entries only when flat with
    no working orders, sized by the shared capital-fraction decision against the
    Runtime exposure snapshot. The existing entry-anchored percent stop/target
    and close-relative trail are kept; a hit cancels orders and latches
    reduce-only closes until actually flat. A position found without recorded
    bracket levels (e.g. after a restart) has them rebuilt from its average fill.
    """

    def __init__(self, config: FastMaBbCrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("stop_loss_pct", "trailing_stop_pct"):
            if not 0.001 <= float(getattr(config, name)) < 1.0:
                raise ValueError(f"{name} must be at least 0.001 and below 1")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be in (0, 1)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_length))
        self._prev_close: float | None = None
        self._prev_fast_ma: float | None = None
        self._vol_stop = 0.0
        self._take_profit = 0.0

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
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if is_long or is_short:
            if self._vol_stop <= 0.0 or self._take_profit <= 0.0:
                # Restart without recorded brackets: rebuild from the actual average fill.
                average = self._average_fill()
                if average is None:
                    self._exit_pending = True
                else:
                    self._set_brackets(average, long=is_long)
            trail = close * (1.0 - float(self.config.trailing_stop_pct))
            trail_short = close * (1.0 + float(self.config.trailing_stop_pct))
            if self._exit_pending or (is_long and (
                self._bracket_hit(long=True, high=high, low=low)
                or low <= trail
            )) or (is_short and (
                self._bracket_hit(long=False, high=high, low=low)
                or high >= trail_short
            )):
                self._clear_brackets()
                self._advance(bar, trade=False)
                self._run_exit_latch(is_long, is_short)
                return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        if not is_long and not is_short:
            if signals["long"]:
                self._enter(OrderSide.BUY, close)
            elif signals["short"]:
                self._enter(OrderSide.SELL, close)

    def _set_brackets(self, price: float, *, long: bool) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        take_pct = float(self.config.take_profit_pct)
        if long:
            self._vol_stop = price * (1.0 - stop_pct)
            self._take_profit = price * (1.0 + take_pct)
        else:
            self._vol_stop = price * (1.0 + stop_pct)
            self._take_profit = price * (1.0 - take_pct)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast_ma
        self._closes.append(close)
        self._fast_ma.update_raw(close)
        bands = self._bands()
        if bands is None or not self._fast_ma.initialized:
            self._prev_close = close
            return None
        _, upper, lower = bands
        fast_ma = float(self._fast_ma.value)
        long_sig = short_sig = False
        if trade and prev_close is not None and prev_fast is not None:
            long_sig = _crossed_over(prev_close, prev_fast, close, fast_ma) and close > upper
            short_sig = _crossed_under(prev_close, prev_fast, close, fast_ma) and close < lower
        self._prev_close = close
        self._prev_fast_ma = fast_ma
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._vol_stop <= 0.0 or self._take_profit <= 0.0:
            return False
        if long:
            return low <= self._vol_stop or high >= self._take_profit
        return high >= self._vol_stop or low <= self._take_profit

    def _clear_brackets(self) -> None:
        self._vol_stop = 0.0
        self._take_profit = 0.0

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()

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
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._set_brackets(price, long=side == OrderSide.BUY)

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
        self._closes.clear()
        self._prev_close = None
        self._prev_fast_ma = None
        self._clear_brackets()
        self._exit_pending = False

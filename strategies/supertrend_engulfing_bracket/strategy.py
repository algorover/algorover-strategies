from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-engulfing-bracket"


@dataclass(frozen=True)
class PriorBar:
    open: float
    high: float
    low: float
    close: float


class ClassicSupertrendTrend:
    """Pine v4 SuperTrend state from FMZ index 3059 source."""

    def __init__(self, *, atr_period: int, multiplier: float) -> None:
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._multiplier = multiplier
        self._prev_up = 0.0
        self._prev_dn = 0.0
        self._prev_close = None
        self._trend = 1
        self._initialized = False

    @property
    def trend(self) -> int:
        return self._trend

    @property
    def ready(self) -> bool:
        return self._initialized and self._atr.initialized

    def update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = (high + low) / 2.0
        self._atr.handle_bar(bar)
        if not self._atr.initialized:
            return
        atr_val = float(self._atr.value)
        up = src - self._multiplier * atr_val
        dn = src + self._multiplier * atr_val
        if not self._initialized:
            self._prev_up = up
            self._prev_dn = dn
            self._trend = 1
            self._initialized = True
            return
        up1 = self._prev_up
        dn1 = self._prev_dn
        prev_close = self._prev_close
        if prev_close is not None:
            if prev_close > up1:
                up = max(up, up1)
            if prev_close < dn1:
                dn = min(dn, dn1)
        if self._trend == -1 and close > dn1:
            self._trend = 1
        elif self._trend == 1 and close < up1:
            self._trend = -1
        self._prev_up = up
        self._prev_dn = dn
        self._prev_close = close

    def reset(self) -> None:
        self._atr.reset()
        self._prev_up = 0.0
        self._prev_dn = 0.0
        self._prev_close = None
        self._trend = 1
        self._initialized = False


def body_pct(open_: float, close: float, high: float, low: float) -> float:
    span = abs(high - low)
    if span <= 0.0:
        return 100.0
    return abs(open_ - close) * 100.0 / span


def is_bull_engulfing(
    prev: PriorBar,
    current: PriorBar,
    *,
    boring_threshold: float,
    engulfing_threshold: float,
    uptrend: bool,
) -> bool:
    boring_prev = body_pct(prev.open, prev.close, prev.high, prev.low) <= boring_threshold
    engulfing_curr = body_pct(current.open, current.close, current.high, current.low) <= engulfing_threshold
    return (
        uptrend
        and prev.close < prev.open
        and current.close > prev.open
        and not boring_prev
        and not engulfing_curr
    )


def is_bear_engulfing(
    prev: PriorBar,
    current: PriorBar,
    *,
    boring_threshold: float,
    engulfing_threshold: float,
    downtrend: bool,
) -> bool:
    boring_prev = body_pct(prev.open, prev.close, prev.high, prev.low) <= boring_threshold
    engulfing_curr = body_pct(current.open, current.close, current.high, current.low) <= engulfing_threshold
    return (
        downtrend
        and prev.close > prev.open
        and current.close < prev.open
        and not boring_prev
        and not engulfing_curr
    )


class SupertrendEngulfingBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    boring_threshold: PositiveFloat = 25.0
    engulfing_threshold: PositiveFloat = 50.0
    stop_level_ticks: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class SupertrendEngulfingBracket(Strategy):
    """SuperTrend-filtered engulfing entries with pattern bracket exits.

    FMZ index 3059 (基于动态吞噬趋势策略Dynamic-Engulfing-Trend-Strategy.md).
    Executable Pine: classic hl2 SuperTrend trend filter; bullish/bearish engulfing in
    trend direction; ``strategy.exit`` stop at signal low/high and limit from
    ``stopLevel`` tick geometry. Unused crossover exit variables omitted. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: SupertrendEngulfingBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend = ClassicSupertrendTrend(
            atr_period=int(config.atr_period),
            multiplier=float(config.atr_multiplier),
        )
        self._previous: PriorBar | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._seed(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        signal = self._seed(bar)
        stop_hit = tp_hit = False
        if in_position:
            stop_hit, tp_hit = self._bracket_legs(long=is_long, high=high, low=low)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        closing = tp_hit
        if tp_hit:
            is_long = is_short = False
        side = None
        levels = (0.0, 0.0)
        if signal is not None:
            signal_side, stop_price, take_profit = signal
            levels = (stop_price, take_profit)
            if signal_side == OrderSide.BUY and not is_long:
                side, closing = OrderSide.BUY, closing or is_short
            elif signal_side == OrderSide.SELL and not is_short:
                side, closing = OrderSide.SELL, closing or is_long
        close = bar.close.as_double()
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close, *levels) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close, *levels)

    def _seed(self, bar: Bar) -> tuple[OrderSide, float, float] | None:
        current = PriorBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        previous = self._previous
        self._supertrend.update(bar)
        self._previous = current
        if previous is None or not self._supertrend.ready or self.instrument is None:
            return None

        uptrend = self._supertrend.trend == 1
        downtrend = self._supertrend.trend == -1
        boring = float(self.config.boring_threshold)
        engulfing = float(self.config.engulfing_threshold)
        tick = self.instrument.price_increment.as_double()
        stop_ticks = int(self.config.stop_level_ticks)

        if is_bull_engulfing(
            previous,
            current,
            boring_threshold=boring,
            engulfing_threshold=engulfing,
            uptrend=uptrend,
        ):
            bull_stop = current.close + stop_ticks * tick
            bull_sl = current.low
            bull_tp = bull_stop + (bull_stop - current.low)
            return OrderSide.BUY, bull_sl, bull_tp

        if is_bear_engulfing(
            previous,
            current,
            boring_threshold=boring,
            engulfing_threshold=engulfing,
            downtrend=downtrend,
        ):
            bear_stop = current.close - stop_ticks * tick
            bear_sl = current.high
            bear_tp = bear_stop - (current.high - bear_stop)
            return OrderSide.SELL, bear_sl, bear_tp
        return None

    def _bracket_legs(self, *, long: bool, high: float, low: float) -> tuple[bool, bool]:
        """Return (stop_hit, take_profit_hit); missing bracket state (restart) exits via the stop path."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True, False
        if long:
            return low <= self._stop_price, high >= self._take_profit_price
        return high >= self._stop_price, low <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop_price: float, take_profit: float) -> None:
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
        self._stop_price = stop_price
        self._take_profit_price = take_profit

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        self._clear_bracket()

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend.reset()
        self._previous = None
        self._clear_bracket()

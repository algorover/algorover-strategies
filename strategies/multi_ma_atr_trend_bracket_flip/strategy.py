from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ma-atr-trend-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MultiMaAtrTrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 13
    trend_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    profit_target_multiplier: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiMaAtrTrendBracketFlip(Strategy):
    """Fast/slow SMA cross with trend SMA filter and ATR stop, target, and trail.

    FMZ index 4185 (Multi-Moving-Average-ATR-Dynamic-Volatility-Strategy.md). Long on
    SMA(5) crossing above SMA(13) with close above SMA(50); short mirrored. Brackets
    refresh each bar from close ± ATR multiples with ATR trailing offset. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    2026-08-18: refresh ATR brackets from the current bar (advance before exit) to
    match Pine ``strategy.exit`` stop/limit/trail_offset on each bar.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens (arming the ATR bracket from that bar) only in ``on_position_closed`` once
    flat with nothing pending. The source ATR stop (fixed at entry, only tightened),
    target and trail are kept; a hit latches a reduce-only close until flat with nothing
    pending. After a restart the entry bracket is unknown, so a position without bracket
    state (or strategy position record) is closed rather than held.
    """

    def __init__(self, config: MultiMaAtrTrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_length))
        self._trend_ma = SimpleMovingAverage(int(config.trend_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._extreme = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._bar_levels = (0.0, 0.0, 0.0, 0.0)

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        signals = self._advance(bar, trade=True)
        risk_hit = in_position and self._stop_hit(high, low, close, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            self._clear_bracket()
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        self._bar_levels = (close, high, low, float(signals["atr"]))
        if signals["long"] and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif signals["short"] and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _stop_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        if not self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # After a restart the entry ATR bracket is unknown: close rather than hold unprotected.
            return True
        return self._manage_exit(high, low, close, is_long=is_long)

    def _open(self, side: OrderSide, price: float) -> None:
        close, high, low, atr = self._bar_levels
        self._arm_bracket(close, high, low, long=side == OrderSide.BUY, atr=atr)
        if not self._enter(side, price):
            self._clear_bracket()

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._trend_ma.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not all(
            x.initialized for x in (self._fast_ma, self._slow_ma, self._trend_ma, self._atr)
        ):
            return None
        fast = float(self._fast_ma.value)
        slow = float(self._slow_ma.value)
        trend = float(self._trend_ma.value)
        atr = float(self._atr.value)
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade or prev_fast is None or prev_slow is None:
            return None
        long_cond = _crossed_over(prev_fast, prev_slow, fast, slow) and close > trend
        short_cond = _crossed_under(prev_fast, prev_slow, fast, slow) and close < trend
        return {"long": long_cond, "short": short_cond, "atr": atr}

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _arm_bracket(self, close: float, high: float, low: float, *, long: bool, atr: float) -> None:
        sl_mult = float(self.config.atr_multiplier)
        tp_mult = float(self.config.profit_target_multiplier)
        trail = sl_mult * atr
        if long:
            self._stop_price = close - atr * sl_mult
            self._take_profit_price = close + atr * tp_mult
            self._extreme = high
            self._trail_stop = self._extreme - trail
        else:
            self._stop_price = close + atr * sl_mult
            self._take_profit_price = close - atr * tp_mult
            self._extreme = low
            self._trail_stop = self._extreme + trail

    def _manage_exit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        atr = float(self._atr.value)
        trail = float(self.config.atr_multiplier) * atr
        if is_long:
            self._stop_price = max(self._stop_price, close - atr * float(self.config.atr_multiplier))
            self._take_profit_price = close + atr * float(self.config.profit_target_multiplier)
            self._extreme = max(self._extreme, high)
            self._trail_stop = max(self._trail_stop, self._extreme - trail)
            return low <= self._stop_price or low <= self._trail_stop or high >= self._take_profit_price
        self._stop_price = min(self._stop_price, close + atr * float(self.config.atr_multiplier))
        self._take_profit_price = close - atr * float(self.config.profit_target_multiplier)
        self._extreme = min(self._extreme, low)
        self._trail_stop = min(self._trail_stop, self._extreme + trail)
        return high >= self._stop_price or high >= self._trail_stop or low <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._extreme = 0.0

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._trend_ma.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None

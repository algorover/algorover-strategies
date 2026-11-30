from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sr-candle-structure-bracket"


@dataclass(frozen=True)
class PriorBar:
    open: float
    high: float
    low: float
    close: float


class SrCandleStructureBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sr_period: PositiveInt = 20
    structure_period: PositiveInt = 20
    stop_buffer_pct: PositiveFloat = 0.5
    take_profit_ratio: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SrCandleStructureBracket(Strategy):
    """Support/resistance candlestick breakout with structure filter and R:R bracket.

    FMZ index 3321 (Market-Structure-Based-Support-Resistance-Zone-Candlestick-Breakout-Strategy.md).
    Bullish engulfing/hammer above support in bullish or ranging structure; bearish
    patterns below resistance in bearish or ranging. Pine ``stopLossPips * mintick`` converted
    to ``stop_buffer_pct`` (0.5% default). Source ``period: 1h``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side (with its bracket) only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    structural bracket (stop ``stop_buffer_pct`` beyond support/resistance, target at
    ``take_profit_ratio`` x risk) is kept; after a restart without bracket state it is
    rebuilt from the current support/resistance and the actual average fill
    (``avg_px_open``), a position that cannot be rebuilt is closed, and a bracket exit
    cancels orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SrCandleStructureBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.01 <= config.stop_buffer_pct <= 99.99:
            raise ValueError("stop_buffer_pct must be between 0.01 and 99.99")
        if not 0.0 < config.take_profit_ratio:
            raise ValueError("take_profit_ratio must be positive")
        sr = int(config.sr_period)
        sp = int(config.structure_period)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=sr)
        self._lows: deque[float] = deque(maxlen=sr)
        self._struct_highs: deque[float] = deque(maxlen=sp + 2)
        self._struct_lows: deque[float] = deque(maxlen=sp + 2)
        self._prev_bar: PriorBar | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        missing = False
        if (in_position and self._stop_price <= 0.0 and self._take_profit_price <= 0.0
                and not self._exit_pending):
            # Restart without bracket state: rebuild it, or exit rather than hold unprotected.
            missing = not self._rebuild_brackets(is_long=is_long)
        hit = missing or (in_position and self._bracket_hit(high, low, is_long=is_long))
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        buffer = float(self.config.stop_buffer_pct) / 100.0
        ratio = float(self.config.take_profit_ratio)
        support, resistance = self._sr_levels()
        if support is None or resistance is None:
            return
        if long_sig and not is_long:
            side, opposite = OrderSide.BUY, is_short
            stop = support * (1.0 - buffer)
            target = close + abs(close - stop) * ratio
        elif short_sig and not is_short:
            side, opposite = OrderSide.SELL, is_long
            stop = resistance * (1.0 + buffer)
            target = close - abs(close - stop) * ratio
        else:
            return
        if opposite:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close, stop, target)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._stop_price = stop
        self._take_profit_price = target
        self._enter(side, close)

    def _sr_levels(self) -> tuple[float | None, float | None]:
        if len(self._highs) < self._highs.maxlen or len(self._lows) < self._lows.maxlen:
            return None, None
        return min(self._lows), max(self._highs)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        current = PriorBar(open_, high, low, close)
        prev = self._prev_bar

        self._highs.append(high)
        self._lows.append(low)
        self._struct_highs.append(high)
        self._struct_lows.append(low)

        long_sig = short_sig = False
        if trade and prev is not None:
            support, resistance = self._sr_levels()
            if support is not None and resistance is not None:
                buy_cond = (self._bullish_engulfing(prev, current) or self._hammer(current)) and close > support
                sell_cond = (
                    self._bearish_engulfing(prev, current) or self._shooting_star(current)
                ) and close < resistance
                bull_trend = self._bullish_trend()
                bear_trend = self._bearish_trend()
                ranging = not bull_trend and not bear_trend
                long_sig = (bull_trend and buy_cond) or (ranging and buy_cond)
                short_sig = (bear_trend and sell_cond) or (ranging and sell_cond)

        self._prev_bar = current
        return long_sig, short_sig

    def _bullish_trend(self) -> bool:
        sp = int(self.config.structure_period)
        if len(self._struct_highs) < sp + 2:
            return False
        highs = list(self._struct_highs)
        lows = list(self._struct_lows)
        return highs[-(sp + 1)] > highs[-(sp + 2)] and lows[-(sp + 1)] > lows[-(sp + 2)]

    def _bearish_trend(self) -> bool:
        sp = int(self.config.structure_period)
        if len(self._struct_highs) < sp + 2:
            return False
        highs = list(self._struct_highs)
        lows = list(self._struct_lows)
        return highs[-(sp + 1)] < highs[-(sp + 2)] and lows[-(sp + 1)] < lows[-(sp + 2)]

    @staticmethod
    def _bullish_engulfing(prev: PriorBar, current: PriorBar) -> bool:
        return (
            prev.close < prev.open
            and current.close > current.open
            and current.close > prev.open
            and current.open < prev.close
        )

    @staticmethod
    def _bearish_engulfing(prev: PriorBar, current: PriorBar) -> bool:
        return (
            prev.close > prev.open
            and current.close < current.open
            and current.close < prev.open
            and current.open > prev.close
        )

    @staticmethod
    def _hammer(bar: PriorBar) -> bool:
        body = abs(bar.close - bar.open)
        span = bar.high - bar.low
        if span <= 0.0:
            return False
        upper = bar.high - max(bar.close, bar.open)
        lower = min(bar.close, bar.open) - bar.low
        return body <= span * 0.3 and lower > body * 2.0 and upper <= body * 0.5

    @staticmethod
    def _shooting_star(bar: PriorBar) -> bool:
        body = abs(bar.close - bar.open)
        span = bar.high - bar.low
        if span <= 0.0:
            return False
        upper = bar.high - max(bar.close, bar.open)
        lower = min(bar.close, bar.open) - bar.low
        return body <= span * 0.3 and upper > body * 2.0 and lower <= body * 0.5

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, target = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = stop
        self._take_profit_price = target
        self._enter(side, price)

    def _rebuild_brackets(self, *, is_long: bool) -> bool:
        """Rebuild the structural bracket from current S/R and ``avg_px_open``."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        support, resistance = self._sr_levels()
        if entry <= 0.0 or support is None or resistance is None:
            return False
        buffer = float(self.config.stop_buffer_pct) / 100.0
        ratio = float(self.config.take_profit_ratio)
        if is_long:
            stop = support * (1.0 - buffer)
            if stop >= entry:
                return False
            self._stop_price = stop
            self._take_profit_price = entry + (entry - stop) * ratio
        else:
            stop = resistance * (1.0 + buffer)
            if stop <= entry:
                return False
            self._stop_price = stop
            self._take_profit_price = entry - (stop - entry) * ratio
        return True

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._highs.clear()
        self._lows.clear()
        self._struct_highs.clear()
        self._struct_lows.clear()
        self._prev_bar = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

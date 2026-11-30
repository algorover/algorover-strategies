from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


class ChartPatternBreakoutAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_tp_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0



class ChartPatternBreakoutAtrBracketFlip(Strategy):
    """Chart-pattern breakout confirmation with ATR brackets.

    FMZ index 4605 (技术图形确认型多周期动量策略-Technical-Chart-Pattern-Confirmation-Momentum-Strategy.md).
    Long when inverse-HS / double-bottom / ascending-triangle and ``close > high[1]``;
    short when double-top / descending-triangle / flag and ``close < low[1]``.
    ``strategy.exit`` at entry close ± 1.5/3.0 ATR. Symmetrical-triangle plot is unused.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine sizing.
    """

    def __init__(self, config: ChartPatternBreakoutAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._atr = _WilderAtr(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._in_position = False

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
        if signals is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._in_position:
            if is_long and (low <= self._stop_price or high >= self._take_profit):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
            elif is_short and (high >= self._stop_price or low <= self._take_profit):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        atr_val = self._atr.value
        if atr_val is None:
            return
        long_sig, short_sig = signals
        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            self._set_brackets(entry=close, atr_val=atr_val, long=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        if short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            self._set_brackets(entry=close, atr_val=atr_val, long=False)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update(high, low, close)
        if len(self._highs) < 5 or self._atr.value is None:
            return None
        hs = list(self._highs)
        ls = list(self._lows)
        h0, h1, h2, h3, h4 = hs[-1], hs[-2], hs[-3], hs[-4], hs[-5]
        l0, l1, l2, l3, l4 = ls[-1], ls[-2], ls[-3], ls[-4], ls[-5]
        head_and_shoulders = (
            h1 > h2 and h1 > h0 and h1 > h3 and h1 > h4 and h0 < h2 and h0 < h3
        )
        double_top = (
            h1 > h2 and h1 > h0 and h1 > h3 and h1 > h4 and h0 < h2 and h0 < h3
        )
        double_bottom = (
            l1 < l2 and l1 < l0 and l1 < l3 and l1 < l4 and l0 > l2 and l0 > l3
        )
        ascending_triangle = h2 < h1 and l2 > l1 and h3 < h2 and l3 > l2
        descending_triangle = h2 > h1 and l2 < l1 and h3 < h2 and l3 < l2
        flag_pattern = h1 < h0 and l1 > l0 and h2 < h1 and l2 < l1
        if not trade:
            return False, False
        long_sig = (head_and_shoulders or double_bottom or ascending_triangle) and close > h1
        short_sig = (double_top or descending_triangle or flag_pattern) and close < l1
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, atr_val: float, long: bool) -> None:
        stop_dist = atr_val * float(self.config.atr_stop_mult)
        tp_dist = atr_val * float(self.config.atr_tp_mult)
        if long:
            self._stop_price = entry - stop_dist
            self._take_profit = entry + tp_dist
        else:
            self._stop_price = entry + stop_dist
            self._take_profit = entry - tp_dist
        self._in_position = True

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._in_position = False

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
                strategy_slug="chart-pattern-breakout-atr-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chart-pattern-breakout-atr-bracket-flip", instrument_id=str(self.config.instrument_id),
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
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._clear_brackets()

        return True

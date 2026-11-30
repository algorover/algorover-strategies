from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Rma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return None
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None


class BbAtrReclaimTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 5
    atr_multiplier: PositiveFloat = 1.0
    tp_sl_ratio: PositiveFloat = 1.5
    candle_size: PositiveFloat = 10.0
    basis_distance: PositiveFloat = 1.5
    use_trailing_stop: bool = True
    warmup_days: PositiveInt = 30


class BbAtrReclaimTrailBracketFlip(Strategy):
    """SMA BB reclaim cross with ATR trail bracket exits.

    FMZ index 4928 (玻尔布带ATR尾随止损策略Bollinger-Bands-ATR-Trailing-Stop-Strategy.md).
    Pine long when ``low[2] < lower1`` and ``crossover(close[1], lower1)`` with bullish
    current bar and basis-distance filter; short mirrors on upper reclaim. ATR(RMA) bands
    ``x2 = low - atr*m`` / ``x = high + atr*m`` set stop; ``strategy.exit`` limit uses
    ``Tp_to_Sl`` risk-reward from entry stop snapshot. ``second_entry`` plot shapes omitted.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``. Pine pip filters kept as
    ``candle_size * 0.0001`` / ``basis_distance * 0.0001`` literals.
    """

    def __init__(self, config: BbAtrReclaimTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._history: deque[dict[str, float]] = deque(maxlen=4)
        self._atr = _Rma(int(config.atr_length))
        self._prev_close: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._atr_long_line = 0.0
        self._atr_short_line = 0.0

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
        if state is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if self.config.use_trailing_stop:
                self._stop_price = max(self._stop_price, self._atr_long_line)
            if low <= self._stop_price or high >= self._take_profit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                is_long = False
        elif is_short:
            if self.config.use_trailing_stop:
                self._stop_price = min(self._stop_price, self._atr_short_line)
            if high >= self._stop_price or low <= self._take_profit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                is_short = False

        if self._has_pending():
            return

        if state["buy"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open_long(state["close"], state["sl_long"])
        elif state["sell"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open_short(state["close"], state["sl_short"])

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = float(self.config.bb_mult) * sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        return basis, basis + dev, basis - dev

    def _true_range(self, high: float, low: float, close: float) -> float:
        if self._prev_close is None:
            return high - low
        return max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        tr = self._true_range(high, low, close)
        self._atr.update(tr)
        buy = sell = False
        sl_long = sl_short = close
        if bands is not None and self._atr.initialized:
            basis, upper, lower = bands
            atr_scaled = float(self._atr.value) * float(self.config.atr_multiplier)
            atr_long_line = low - atr_scaled
            atr_short_line = high + atr_scaled
            self._atr_long_line = atr_long_line
            self._atr_short_line = atr_short_line
            if len(self._history) >= 2:
                bar_1 = self._history[-1]
                bar_2 = self._history[-2]
                body_max = float(self.config.candle_size) * 0.0001
                dist_min = float(self.config.basis_distance) * 0.0001
                reclaim_long = _crossed_over(
                    bar_2["close"],
                    bar_1["lower"],
                    bar_1["close"],
                    lower,
                )
                reclaim_short = _crossed_under(
                    bar_2["close"],
                    bar_1["upper"],
                    bar_1["close"],
                    upper,
                )
                buy = (
                    bar_2["low"] < lower
                    and reclaim_long
                    and (bar_1["close"] - bar_1["open"]) < body_max
                    and close > open_
                    and (basis - close) > dist_min
                )
                sell = (
                    bar_2["high"] > upper
                    and reclaim_short
                    and (bar_1["open"] - bar_1["close"]) < body_max
                    and close < open_
                    and (close - basis) > dist_min
                )
                sl_long = bar_1["x2"]
                sl_short = bar_1["x"]
            self._history.append(
                {
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "basis": basis,
                    "upper": upper,
                    "lower": lower,
                    "x": atr_short_line,
                    "x2": atr_long_line,
                },
            )
        self._prev_close = close
        if bands is None or not self._atr.initialized or not trade:
            return None
        flat = not self.portfolio.is_net_long(
            self.config.instrument_id,
        ) and not self.portfolio.is_net_short(self.config.instrument_id)
        return {
            "buy": buy and flat,
            "sell": sell and flat,
            "close": close,
            "sl_long": sl_long,
            "sl_short": sl_short,
        }

    def _open_long(self, entry: float, stop: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        ratio = float(self.config.tp_sl_ratio)
        self._entry_price = entry
        self._stop_price = stop
        self._take_profit = entry + ratio * (entry - stop)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _open_short(self, entry: float, stop: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        ratio = float(self.config.tp_sl_ratio)
        self._entry_price = entry
        self._stop_price = stop
        self._take_profit = entry + ratio * (entry - stop)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        # bracket 仅对入场走 managed sizing，止损/止盈保持 reduce-only。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bb-atr-reclaim-trail-bracket-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bb-atr-reclaim-trail-bracket-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._history.clear()
        self._atr.reset()
        self._prev_close = None
        self._clear_bracket()

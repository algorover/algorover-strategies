from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self._period = period
        self._window: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._window.append(value)
        if len(self._window) < self._period:
            return None
        denom = self._period * (self._period + 1) / 2.0
        return sum(v * (i + 1) for i, v in enumerate(self._window)) / denom

    def reset(self) -> None:
        self._window.clear()


class _MavilimW:
    def __init__(self, fmal: int, smal: int) -> None:
        tmal = fmal + smal
        fmal2 = smal + tmal
        ftmal = tmal + fmal2
        smal2 = fmal2 + ftmal
        self._stages = [
            _WeightedMovingAverage(fmal),
            _WeightedMovingAverage(smal),
            _WeightedMovingAverage(tmal),
            _WeightedMovingAverage(fmal2),
            _WeightedMovingAverage(ftmal),
            _WeightedMovingAverage(smal2),
        ]

    def update(self, close: float) -> float | None:
        stage = close
        for wma in self._stages:
            nxt = wma.update(stage)
            if nxt is None:
                return None
            stage = nxt
        return stage

    def reset(self) -> None:
        for wma in self._stages:
            wma.reset()


class _Swma:
    """Pine ``ta.swma`` with fixed length 4."""

    def __init__(self) -> None:
        self._buf: deque[float] = deque(maxlen=4)

    def update(self, value: float) -> float | None:
        self._buf.append(value)
        if len(self._buf) < 4:
            return None
        b = list(self._buf)
        return (b[3] + 2.0 * b[2] + 2.0 * b[1] + b[0]) / 6.0

    def reset(self) -> None:
        self._buf.clear()


class DarvasBoxMavwRviBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    box_length: PositiveInt = 5
    fmal: PositiveInt = 3
    smal: PositiveInt = 5
    rvi_length: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.35
    warmup_days: PositiveInt = 120


class DarvasBoxMavwRviBracketFlip(Strategy):
    """Darvas box breakout with MavilimW filter, box stop, and RVI profit exit.

    FMZ index 5644 (震动宝盒量化交易策略Trending-Darvas-Box-Quantitative-Trading-Strategy.md).
    Long on ``crossover(close, TopBox)`` with ``close > MAVW``; short on
    ``crossunder(close, BottomBox)`` with ``close < MAVW``. ``strategy.exit`` stop
    at opposite box edge; ``strategy.close`` when open trade is profitable and
    RVI crosses signal. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    ``order_fraction`` replaces Pine percent-of-equity sizing.
    """

    def __init__(self, config: DarvasBoxMavwRviBracketFlipConfig) -> None:
        super().__init__(config)
        if int(config.box_length) < 3:
            raise ValueError("box_length must be at least 3")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        box_len = int(config.box_length)
        self._highs: deque[float] = deque(maxlen=box_len)
        self._lows: deque[float] = deque(maxlen=box_len)
        self._latest_new_high: float | None = None
        self._bars_since_new_high: int | None = None
        self._top_box: float | None = None
        self._bottom_box: float | None = None
        self._prev_close: float | None = None
        self._mavw = _MavilimW(int(config.fmal), int(config.smal))
        self._swma_co = _Swma()
        self._swma_hl = _Swma()
        self._swma_sig = _Swma()
        self._co_sums: deque[float] = deque(maxlen=int(config.rvi_length))
        self._hl_sums: deque[float] = deque(maxlen=int(config.rvi_length))
        self._prev_rvi: float | None = None
        self._prev_sig: float | None = None
        self._stop_price = 0.0
        self._entry_price = 0.0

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
        long_sig, short_sig, long_close, short_close = signals or (False, False, False, False)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        stop_hit = ((is_long and bar.low.as_double() <= self._stop_price)
                    or (is_short and bar.high.as_double() >= self._stop_price))
        if (is_long or is_short) and (
            self._exit_pending or self._stop_price <= 0 or stop_hit
            or (is_long and long_close) or (is_short and short_close)
        ):
            self._exit_pending = True
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_long or is_short or self._has_pending():
            return
        self._exit_pending = False
        self._clear_bracket()
        if long_sig:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_sig:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_top = self._top_box
        prev_bottom = self._bottom_box

        previous_k1 = max(self._highs) if self._highs else None
        is_new_high = previous_k1 is not None and high > previous_k1
        if is_new_high:
            self._latest_new_high = high
            self._bars_since_new_high = 0
        elif self._bars_since_new_high is not None:
            self._bars_since_new_high += 1

        self._highs.append(high)
        self._lows.append(low)
        box_len = int(self.config.box_length)
        if len(self._highs) >= box_len:
            k2 = max(list(self._highs)[-(box_len - 1) :])
            k3 = max(list(self._highs)[-(box_len - 2) :])
            if (
                self._bars_since_new_high == box_len - 2
                and k3 < k2
                and self._latest_new_high is not None
            ):
                self._top_box = self._latest_new_high
                self._bottom_box = min(self._lows)

        mavw = self._mavw.update(close)
        co_swma = self._swma_co.update(close - open_)
        hl_swma = self._swma_hl.update(high - low)
        if mavw is None or co_swma is None or hl_swma is None:
            self._prev_close = close
            return None
        self._co_sums.append(co_swma)
        self._hl_sums.append(hl_swma)
        if len(self._co_sums) < int(self.config.rvi_length):
            self._prev_close = close
            return None
        hl_total = sum(self._hl_sums)
        if hl_total == 0.0:
            self._prev_close = close
            return None
        rvi = sum(self._co_sums) / hl_total
        sig = self._swma_sig.update(rvi)
        if sig is None:
            self._prev_close = close
            self._prev_rvi = rvi
            return None

        long_sig = short_sig = long_close = short_close = False
        if trade and prev_close is not None and prev_top is not None and self._top_box is not None:
            long_sig = (
                prev_close <= prev_top
                and close > self._top_box
                and close > mavw
            )
        if (
            trade
            and prev_close is not None
            and prev_bottom is not None
            and self._bottom_box is not None
        ):
            short_sig = (
                prev_close >= prev_bottom
                and close < self._bottom_box
                and close < mavw
            )

        prev_rvi = self._prev_rvi
        prev_sig = self._prev_sig
        if trade and prev_rvi is not None and prev_sig is not None and self._entry_price > 0.0:
            if self.portfolio is not None and self.portfolio.is_net_long(self.config.instrument_id):
                long_close = (
                    close > self._entry_price
                    and _crossed_under(prev_rvi, prev_sig, rvi, sig)
                )
            elif self.portfolio is not None and self.portfolio.is_net_short(self.config.instrument_id):
                short_close = (
                    close < self._entry_price
                    and _crossed_over(prev_rvi, prev_sig, rvi, sig)
                )

        self._prev_close = close
        self._prev_rvi = rvi
        self._prev_sig = sig
        if not trade:
            return None
        return long_sig, short_sig, long_close, short_close

    def _enter(self, side: OrderSide, price: float) -> None:
        stop = self._bottom_box if side == OrderSide.BUY else self._top_box
        if stop is None or stop <= 0 or price <= 0:
            return
        if (side == OrderSide.BUY and stop >= price) or (side == OrderSide.SELL and stop <= price):
            return
        qty = self._qty(price)
        if qty is None:
            return
        self._entry_price = price
        if side == OrderSide.BUY and self._bottom_box is not None:
            self._stop_price = float(self._bottom_box)
        elif side == OrderSide.SELL and self._top_box is not None:
            self._stop_price = float(self._top_box)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_slug="darvas-box-mavw-rvi-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="darvas-box-mavw-rvi-bracket-flip", instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._latest_new_high = None
        self._bars_since_new_high = None
        self._top_box = None
        self._bottom_box = None
        self._prev_close = None
        self._mavw.reset()
        self._swma_co.reset()
        self._swma_hl.reset()
        self._swma_sig.reset()
        self._co_sums.clear()
        self._hl_sums.clear()
        self._prev_rvi = None
        self._prev_sig = None
        self._stop_price = 0.0
        self._entry_price = 0.0

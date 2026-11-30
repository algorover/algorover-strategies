from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbRsiMidlineFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 235
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 2
    rsi_midline: float = 50.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 300


class BbRsiMidlineFlip(Strategy):
    """RSI midline cross with Bollinger touch entries and basis exits.

    FMZ index 3378 (FNGU-Quantitative-Trading-Strategy-Based-on-Bollinger-Bands-and-
    RSI.md). Long when ``crossover(rsi, 50)`` and ``buyEntry`` (lower-band touch /
    cross); close long above basis. Short when ``crossunder(rsi, 50)`` and
    ``close > upper``; close short below basis. EMA in Pine is plot-only. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiMidlineFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 1)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_rsi: float | None = None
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
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop = float(self.config.stop_loss_pct) / 100.0
        if is_long and self._entry_price > 0.0 and low <= self._entry_price * (1.0 - stop):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
        elif is_short and self._entry_price > 0.0 and high >= self._entry_price * (1.0 + stop):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False
        if is_long and state["close_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
        if is_short and state["close_short"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False
        if state["long_entry"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close
        elif state["short_entry"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._enter(OrderSide.SELL, close):
                self._entry_price = close

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _buy_entry(
        self,
        close: float,
        low: float,
        prev_close: float | None,
        prev_lower: float | None,
        basis: float,
        lower: float,
    ) -> bool:
        cross_lower = (
            prev_close is not None
            and prev_lower is not None
            and _crossed_over(prev_close, prev_lower, close, lower)
        )
        rebound = (close < lower and close > basis) or (low < lower and close > basis)
        return cross_lower or rebound

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_rsi = self._prev_rsi
        self._closes.append(close)
        self._rsi.update_raw(close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            return None
        basis, upper, lower = bands
        rsi = float(self._rsi.value)
        mid = float(self.config.rsi_midline)
        if prev_rsi is None or prev_close is None or prev_lower is None or prev_upper is None:
            self._prev_close = close
            self._prev_lower = lower
            self._prev_upper = upper
            self._prev_rsi = rsi
            return None
        buy_entry = self._buy_entry(close, low, prev_close, prev_lower, basis, lower)
        long_entry = _crossed_over(prev_rsi, mid, rsi, mid) and buy_entry
        short_entry = _crossed_under(prev_rsi, mid, rsi, mid) and close > upper
        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper
        self._prev_rsi = rsi
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "close_long": close > basis,
            "close_short": close < basis,
        }

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
            return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-midline-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-midline-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._prev_rsi = None
        self._entry_price = 0.0

from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _max2(a: float, b: float) -> float:
    return a if a >= b else b


def _compute_value(
    close: float,
    open_: float,
    high: float,
    low: float,
    prev_close: float,
    prev_open: float,
) -> float:
    # Pine compares close[1] with the current bar open, not open[1].
    if close < open_:
        if prev_close > open_:
            return _max2(close - open_, high - low)
        return high - low
    if close > open_:
        if prev_close > open_:
            return _max2(prev_close - low, high - close)
        return _max2(open_ - low, high - close)
    if high - close > close - low:
        if prev_close > open_:
            return _max2(prev_close - open_, high - low)
        return high - low
    if high - close < close - low:
        if close > open_:
            return _max2(close - low, high - close)
        return open_ - low
    if close > open_:
        return _max2(prev_close - open_, high - close)
    if prev_close < open_:
        return _max2(open_ - low, high - close)
    return high - low


def _compute_value2(
    close: float,
    open_: float,
    high: float,
    low: float,
    prev_close: float,
    prev_open: float,
) -> float:
    # Pine compares close[1] with the current bar open, not open[1].
    if close < open_:
        if prev_close < open_:
            return _max2(high - prev_close, close - low)
        return _max2(high - open_, close - low)
    if close > open_:
        if prev_close > open_:
            return high - low
        return _max2(open_ - prev_close, high - low)
    if high - close > close - low:
        if prev_close < open_:
            return _max2(high - prev_close, close - low)
        return high - open_
    if high - close < close - low:
        if prev_close > open_:
            return high - low
        return _max2(open_ - close, high - low)
    if prev_close > open_:
        return _max2(high - open_, close - low)
    if prev_close < open_:
        return _max2(open_ - close, high - low)
    return high - low


class BullBearBalanceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sell_level: float = -15.0
    buy_level: float = 15.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 90


class BullBearBalanceFlip(Strategy):
    """Bull and bear balance sticky long/short flip.

    FMZ index 4123 (多空力量平衡策略Bull-and-Bear-Balance-Strategy.md).
    Pine ``nBBB = value2 - value`` with sticky ``pos``; ``strategy.entry`` long/short
    on ``possig``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-18: value/value2 gates compare ``close[1]`` to current ``open``.
    """

    def __init__(self, config: BullBearBalanceFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pos = 0
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None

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
        target = self._advance(bar, trade=True)
        if self._loss_stop_hit(bar.close.as_double()):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if target is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if target > 0:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif target < 0:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_open = self._prev_open
        prev_high = self._prev_high
        prev_low = self._prev_low

        target: int | None = None
        if (
            prev_close is not None
            and prev_open is not None
            and prev_high is not None
            and prev_low is not None
        ):
            value = _compute_value(close, open_, high, low, prev_close, prev_open)
            value2 = _compute_value2(close, open_, high, low, prev_close, prev_open)
            nbbb = value2 - value
            if nbbb < float(self.config.sell_level):
                self._pos = -1
            elif nbbb >= float(self.config.buy_level):
                self._pos = 1
            possig = self._pos
            if self.config.reverse:
                possig = -possig if possig != 0 else 0
            if trade:
                target = possig

        self._prev_close = close
        self._prev_open = open_
        self._prev_high = high
        self._prev_low = low
        return target

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bull-bear-balance-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bull-bear-balance-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def _loss_stop_hit(self, close: float) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return False
        avg_px = float(positions[0].avg_px_open)
        threshold = float(self.config.stop_loss_pct) / 100.0
        if self.portfolio.is_net_long(self.config.instrument_id):
            return close <= avg_px * (1.0 - threshold)
        if self.portfolio.is_net_short(self.config.instrument_id):
            return close >= avg_px * (1.0 + threshold)
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pos = 0
        self._prev_close = None
        self._prev_open = None
        self._prev_high = None
        self._prev_low = None

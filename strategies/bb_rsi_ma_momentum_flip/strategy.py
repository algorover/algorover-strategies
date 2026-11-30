from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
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


class BbRsiMaMomentumFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bb_mult_inner: PositiveFloat = 1.0
    rsi_length: PositiveInt = 14
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    ma_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90


class BbRsiMaMomentumFlip(Strategy):
    """BB contraction filter with RSI extreme entries and MA exits.

    FMZ index 3323 (Trend-Following-Strategy-Based-on-Bollinger-Bands-RSI-and-Moving-Average.md).
    Long when ``rsi > overbought`` and BB not contracting; short when ``rsi < oversold``.
    Exit long on ``close < ma``; exit short on ``close > ma``. Source ``period: 1d``.
    Pine ``stop_loss_percent`` input is unused in executable logic.

    Changelog 2026-08-14: mirror Pine's post-entry ``exitLong``/``exitShort`` block so
    same-bar enter-then-exit (e.g. flat + enterLong + exitLong) does not leave a spurious position.
    """

    def __init__(self, config: BbRsiMaMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._prev_stdev: float | None = None
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._ma = SimpleMovingAverage(int(config.ma_length))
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
        if signals is None or self._has_pending():
            return

        enter_long, enter_short, exit_long, exit_short = signals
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

        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if enter_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                if self._enter(OrderSide.BUY, close):
                    self._entry_price = close
        if enter_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                if self._enter(OrderSide.SELL, close):
                    self._entry_price = close

        if exit_long and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if exit_short and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.handle_bar(bar)
        self._ma.handle_bar(bar)
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len or not self._rsi.initialized or not self._ma.initialized:
            if len(self._closes) >= bb_len:
                stdev = pstdev(list(self._closes)[-bb_len:])
                self._prev_stdev = stdev
            return None

        stdev = pstdev(list(self._closes)[-bb_len:])
        prev_stdev = self._prev_stdev
        self._prev_stdev = stdev
        if prev_stdev is None:
            return None

        bb_contracting = stdev < prev_stdev
        rsi = float(self._rsi.value)
        ma = float(self._ma.value)
        if not trade:
            return None

        enter_long = rsi > float(self.config.overbought) and not bb_contracting
        enter_short = rsi < float(self.config.oversold) and not bb_contracting
        exit_long = close < ma
        exit_short = close > ma
        return enter_long, enter_short, exit_long, exit_short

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
                strategy_slug="bb-rsi-ma-momentum-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-ma-momentum-flip",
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
        self._prev_stdev = None
        self._rsi.reset()
        self._ma.reset()
        self._entry_price = 0.0

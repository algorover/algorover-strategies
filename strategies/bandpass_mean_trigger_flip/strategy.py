from __future__ import annotations

import math
from collections import deque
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


class BandpassMeanTriggerFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    delta: float = 0.5
    trigger: float = 0.0
    trade_reverse: bool = False
    notional_fraction: PositiveFloat = 0.30
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 120


class BandpassMeanTriggerFlip(Strategy):
    """Bandpass filter mean versus trigger sticky long/short flip.

    FMZ index 4519 (带通滤波趋势提取策略Bandpass-Filtering-Trend-Extraction-Strategy.md).
    Pine: recursive bandpass on ``hl2``, ``sma(bpf, 2*Length)`` as ``xMean``; sticky
    ``pos`` when ``xMean`` is above/below ``Trigger`` (0); ``strategy.entry`` both sides.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-19: bpf SMA deque maxlen matched ``2*length+2`` but divisor
    was ``2*length`` — fixed to exact Pine ``sma(bpf, 2*Length)`` window.
    """

    def __init__(self, config: BandpassMeanTriggerFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        length = int(config.length)
        beta = math.cos(math.pi * (360.0 / length) / 180.0)
        gamma = 1.0 / math.cos(math.pi * (720.0 * float(config.delta) / length) / 180.0)
        self._alpha = gamma - math.sqrt(gamma * gamma - 1.0)
        self._beta = beta
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hl2_prev1 = 0.0
        self._hl2_prev2 = 0.0
        self._bpf_prev1 = 0.0
        self._bpf_prev2 = 0.0
        self._bpf_values: deque[float] = deque(maxlen=2 * length)
        self._pos = 0
        self._prev_possig: int | None = None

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
        possig = self._advance(bar, trade=True)
        if possig is None or self._has_pending():
            return
        if self._prev_possig == possig:
            return
        self._prev_possig = possig
        self._apply_signal(possig, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        bpf = (
            0.5 * (1.0 - self._alpha) * (hl2 - self._hl2_prev2)
            + self._beta * (1.0 + self._alpha) * self._bpf_prev1
            - self._alpha * self._bpf_prev2
        )
        self._bpf_prev2 = self._bpf_prev1
        self._bpf_prev1 = bpf
        self._hl2_prev2 = self._hl2_prev1
        self._hl2_prev1 = hl2
        self._bpf_values.append(bpf)

        mean_len = 2 * int(self.config.length)
        if len(self._bpf_values) < mean_len:
            return None

        x_mean = sum(self._bpf_values) / mean_len
        trigger = float(self.config.trigger)
        if x_mean > trigger:
            self._pos = 1
        elif x_mean < trigger:
            self._pos = -1

        if not trade:
            return None

        possig = self._pos
        if self.config.trade_reverse:
            if possig == 1:
                return -1
            if possig == -1:
                return 1
        return possig

    def _apply_signal(self, possig: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bandpass-mean-trigger-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bandpass-mean-trigger-flip", instrument_id=str(self.config.instrument_id), context={"initial_capital": decision.initial_capital, "leverage": decision.leverage, "order_fraction": decision.order_fraction, "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hl2_prev1 = 0.0
        self._hl2_prev2 = 0.0
        self._bpf_prev1 = 0.0
        self._bpf_prev2 = 0.0
        self._bpf_values.clear()
        self._pos = 0
        self._prev_possig = None

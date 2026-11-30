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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def binomial_cdf(success: int, trials: int, prob: float) -> float:
    q = 1.0 - prob
    cdf = 0.0
    for i in range(success + 1):
        coef = math.comb(trials, i)
        cdf += coef * (prob**i) * (q ** (trials - i))
    return cdf


class BinomialCdfEmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lt_lookback: PositiveInt = 100
    cdf_lookback: PositiveInt = 20
    ema_fast: PositiveInt = 10
    ema_slow: PositiveInt = 20
    warmup_days: PositiveInt = 130
    max_total_exposure_fraction: PositiveFloat = 0.30


class BinomialCdfEmaLong(Strategy):
    """Binomial CDF dual-EMA long-only reversion system.

    FMZ index 2994 — Price-Extreme-Reversion-Strategy-Based-on-Binomial-Distribution.md.
    Counts up closes over 20 bars vs long-run up-rate over 100 bars, maps to binomial
    CDF, then trades long when fast EMA crosses above slow EMA on the CDF series.
    """

    def __init__(self, config: BinomialCdfEmaLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
        self._up_flags: deque[int] = deque(maxlen=int(config.lt_lookback))
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update(bar)
        buy, sell = self._signal_snapshot()
        if buy is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if buy and not is_long:
            self._enter(close)
        elif sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _signal_snapshot(self) -> tuple[bool | None, bool | None]:
        if self._ema_fast is None or self._ema_slow is None:
            return None, None
        buy = self._ema_fast > self._ema_slow
        sell = self._ema_fast < self._ema_slow
        return buy, sell

    def _update(self, bar: Bar) -> None:
        close = bar.close.as_double()
        up = 0
        if self._prev_close is not None and close > self._prev_close:
            up = 1
        self._prev_close = close
        self._up_flags.append(up)
        if len(self._up_flags) < int(self.config.lt_lookback):
            return

        prob = sum(self._up_flags) / len(self._up_flags)
        recent = list(self._up_flags)[-int(self.config.cdf_lookback) :]
        up_bars = sum(recent)
        cdf = binomial_cdf(up_bars, int(self.config.cdf_lookback), prob)

        self._ema_fast = ema_next(self._ema_fast, cdf, int(self.config.ema_fast))
        self._ema_slow = ema_next(self._ema_slow, cdf, int(self.config.ema_slow))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="binomial-cdf-ema-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="binomial-cdf-ema-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._up_flags.clear()
        self._ema_fast = None
        self._ema_slow = None

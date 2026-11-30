from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbStochKdLowerLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 14
    bb_mult: PositiveFloat = 2.0
    kd_length: PositiveInt = 14
    kd_smooth: PositiveInt = 3
    warmup_days: PositiveInt = 90


class BbStochKdLowerLong(Strategy):
    """Long-only lower-band plus Stochastic K/D gold-cross; basis or upper exit.

    FMZ index 4460 (Bollinger-Bands-and-Stochastic-KD-Crossover-Strategy.md).
    Executable Pine: enter long when ``close < lower`` and ``crossover(k, d)``;
    ``strategy.close`` when ``crossunder(close, basis)`` or ``close > upper``.
    Raw ``ta.stoch`` then ``sma(k, kdSmooth)`` for D. Unused ``kdD`` input omitted.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbStochKdLowerLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = max(int(config.bb_length), int(config.kd_length)) + 2
        self._closes: deque[float] = deque(maxlen=window)
        self._highs: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
        self._k_values: deque[float] = deque(maxlen=int(config.kd_smooth))
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None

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

        buy, exit_long = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if buy and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            is_long = True
        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _stoch_kd(self) -> tuple[float, float] | None:
        kd_len = int(self.config.kd_length)
        kd_smooth = int(self.config.kd_smooth)
        if len(self._closes) < kd_len or len(self._highs) < kd_len:
            return None
        hh = max(list(self._highs)[-kd_len:])
        ll = min(list(self._lows)[-kd_len:])
        close = self._closes[-1]
        if hh == ll:
            k = 100.0
        else:
            k = 100.0 * (close - ll) / (hh - ll)
        self._k_values.append(k)
        if len(self._k_values) < kd_smooth:
            return None
        d = sum(self._k_values) / kd_smooth
        return k, d

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_basis = self._prev_basis
        prev_k = self._prev_k
        prev_d = self._prev_d
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        bands = self._bands()
        stoch = self._stoch_kd()
        if bands is None or stoch is None:
            if bands is not None:
                basis, _, _ = bands
                self._prev_basis = basis
            if stoch is not None:
                k, d = stoch
                self._prev_k = k
                self._prev_d = d
            self._prev_close = close
            return (False, False) if trade else None

        basis, upper, lower = bands
        k, d = stoch
        buy = exit_long = False
        if prev_k is not None and prev_d is not None and trade:
            buy = close < lower and crossed_over(prev_k, prev_d, k, d)
            exit_basis = (
                prev_close is not None
                and prev_basis is not None
                and crossed_under(prev_close, prev_basis, close, basis)
            )
            exit_long = exit_basis or close > upper

        self._prev_close = close
        self._prev_basis = basis
        self._prev_k = k
        self._prev_d = d
        if not trade:
            return None
        return buy, exit_long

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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-stoch-kd-lower-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stoch-kd-lower-long",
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._k_values.clear()
        self._prev_close = None
        self._prev_basis = None
        self._prev_k = None
        self._prev_d = None

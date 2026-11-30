from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _rolling_wma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    weights = range(1, length + 1)
    denom = sum(weights)
    return sum(w * v for w, v in zip(weights, window, strict=True)) / denom


class CbmaBbBreakerFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    bb_length: PositiveInt = 12
    bb_mult: PositiveFloat = 2.3
    ema_length: PositiveInt = 11
    ema_gain_limit: PositiveInt = 50
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class CbmaBbBreakerFlip(Strategy):
    """CBMA Bollinger band breakout flip with band stop brackets.

    FMZ index 5055 (CBMA-Bollinger-Bands-Breaker-Strategy.md). Long on
    ``crossover(close, lower)`` with stop at the lower band; short on
    ``crossunder(close, upper)`` with stop at the upper band. CBMA basis
    (adaptive EC + HMA blend) replaces Pine ``regular=false`` default.
    Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: CbmaBbBreakerFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=max(length * 2 + 8, 32))
        self._hma_diffs: deque[float] = deque(maxlen=max(int(round(sqrt(length))), 1) + 2)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._ec: float | None = None
        self._alpha = 2.0 / (int(config.ema_length) + 1.0)
        self._gain = float(config.ema_gain_limit) / 10.0
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._stop_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long and self._stop_price > 0.0 and low <= self._stop_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            is_long = False
        elif is_short and self._stop_price > 0.0 and high >= self._stop_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            is_short = False

        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        if state["long"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = state["lower"]
        elif state["short"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = state["upper"]

    def _calc_hma(self, closes: list[float]) -> float | None:
        length = int(self.config.bb_length)
        half = max(length // 2, 1)
        sqrt_len = max(int(round(sqrt(length))), 1)
        wma_half = _rolling_wma(closes, half)
        wma_full = _rolling_wma(closes, length)
        if wma_half is None or wma_full is None:
            return None
        self._hma_diffs.append(2.0 * wma_half - wma_full)
        return _rolling_wma(list(self._hma_diffs), sqrt_len)

    def _cbma(self, close: float) -> float | None:
        closes = list(self._closes)
        self._ema.update_raw(close)
        if not self._ema.initialized:
            return None
        ema = float(self._ema.value)
        prev_ec = self._ec if self._ec is not None else ema
        self._ec = self._alpha * (ema + self._gain * (close - prev_ec)) + (1.0 - self._alpha) * prev_ec
        hull = self._calc_hma(closes)
        if hull is None:
            return None
        return (self._ec + hull) / 2.0

    def _bands(self, close: float) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        basis = self._cbma(close)
        if basis is None:
            return None
        window = list(self._closes)[-length:]
        dev = float(self.config.bb_mult) * sqrt(sum((x - sum(window) / length) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        self._closes.append(close)
        bands = self._bands(close)
        if bands is None or prev_close is None or prev_lower is None or prev_upper is None:
            if bands is not None:
                _, upper, lower = bands
                self._prev_close = close
                self._prev_lower = lower
                self._prev_upper = upper
            return None
        _, upper, lower = bands
        long_sig = _crossed_over(prev_close, prev_lower, close, lower)
        short_sig = _crossed_under(prev_close, prev_upper, close, upper)
        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "lower": lower, "upper": upper}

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
                strategy_slug="cbma-bb-breaker-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cbma-bb-breaker-flip", instrument_id=str(self.config.instrument_id),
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
        self._closes.clear()
        self._hma_diffs.clear()
        self._ema.reset()
        self._ec = None
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._stop_price = 0.0

        return True

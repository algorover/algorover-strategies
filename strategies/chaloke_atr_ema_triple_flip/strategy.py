from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * src + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class ChalokeAtrEmaTripleFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 9
    mid_period: PositiveInt = 15
    long_period: PositiveInt = 24
    investment_term: PositiveInt = 5
    atr_period: PositiveInt = 5
    order_fraction: PositiveFloat = 0.30
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class ChalokeAtrEmaTripleFlip(Strategy):
    """Chaloke ATR-adjusted triple EMA cross flip.

    FMZ index 5422 (趋势跟踪移动平均指标策略Moving-Average-Trend-Tracking-Strategy.md).
    Executable Pine: long on ``crossover(Sht, Mid) and close > Sht``; short on
    ``crossunder(Sht, Lng) or close < Lng`` with ATR-scaled EMA lines. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.

    2026-08-21: ATR length follows Pine ``investment_term``; scale uses ``atr_period``.
    """

    def __init__(self, config: ChalokeAtrEmaTripleFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _WilderRma(int(config.investment_term))
        self._ema_short = _PineEma(int(config.short_period))
        self._ema_mid = _PineEma(int(config.mid_period))
        self._ema_long = _PineEma(int(config.long_period))
        self._ema_short_prev_close = _PineEma(int(config.short_period))
        self._ema_mid_prev_close = _PineEma(int(config.mid_period))
        self._ema_long_prev_close = _PineEma(int(config.long_period))
        self._close_window: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._prev_sht: float | None = None
        self._prev_mid: float | None = None
        self._prev_lng: float | None = None
        self._atr_scale = 2.0 * float(config.atr_period) / 10.0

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
        go_long, go_short = signals
        if not go_long and not go_short:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if go_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif go_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        tr = high - low
        if prev_close is not None:
            tr = max(tr, abs(high - prev_close), abs(low - prev_close))
        atr_val = self._atr.update(tr)
        if prev_close is not None:
            self._ema_short_prev_close.update(prev_close)
            self._ema_mid_prev_close.update(prev_close)
            self._ema_long_prev_close.update(prev_close)
        self._ema_short.update(close)
        self._ema_mid.update(close)
        self._ema_long.update(close)
        self._close_window.append(close)
        self._prev_close = close
        if (
            atr_val is None
            or self._ema_short.value is None
            or self._ema_mid.value is None
            or self._ema_long.value is None
            or self._ema_short_prev_close.value is None
            or self._ema_mid_prev_close.value is None
            or self._ema_long_prev_close.value is None
            or len(self._close_window) < 3
        ):
            return None
        atrx = self._atr_scale * atr_val
        s = self._ema_short.value - atrx
        m = self._ema_mid.value - atrx
        lg = self._ema_long.value - atrx
        at_high = close >= max(self._close_window)
        if at_high:
            sht, mid, lng = s, m, lg
        else:
            sht = self._ema_short_prev_close.value - atrx
            mid = self._ema_mid_prev_close.value - atrx
            lng = self._ema_long_prev_close.value - atrx
        prev_sht, prev_mid, prev_lng = self._prev_sht, self._prev_mid, self._prev_lng
        self._prev_sht, self._prev_mid, self._prev_lng = sht, mid, lng
        if prev_sht is None or prev_mid is None or prev_lng is None:
            return None
        go_long = _crossed_over(prev_sht, prev_mid, sht, mid) and close > sht
        go_short = _crossed_under(prev_sht, prev_lng, sht, lng) or close < lng
        if not trade:
            return None
        return go_long, go_short

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="chaloke-atr-ema-triple-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chaloke-atr-ema-triple-flip", instrument_id=str(self.config.instrument_id),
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
        self._atr.reset()
        self._ema_short.reset()
        self._ema_mid.reset()
        self._ema_long.reset()
        self._ema_short_prev_close.reset()
        self._ema_mid_prev_close.reset()
        self._ema_long_prev_close.reset()
        self._close_window.clear()
        self._prev_close = None
        self._prev_sht = None
        self._prev_mid = None
        self._prev_lng = None

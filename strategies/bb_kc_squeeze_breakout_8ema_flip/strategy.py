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


def _population_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class BbKcSqueezeBreakout8emaFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    atr_length: PositiveInt = 20
    bb_squeeze_width: PositiveFloat = 3.0
    bb_squeeze_check: bool = True
    bb_in_kc_check: bool = False
    ema_trend_check: bool = False
    ema_exit_length: PositiveInt = 8
    warmup_days: PositiveInt = 30


class BbKcSqueezeBreakout8emaFlip(Strategy):
    """BB/KC squeeze breakout with optional EMA stack filter and 8EMA exit.

    FMZ index 4816 (Volatility-Squeeze-Breakout-Strategy.md). Close above upper BB or
    below lower BB after squeeze width check; optional KC/EMA filters default off in Pine.
    Pine stop-entry at bar high/low approximated with market entry. Exit on 8EMA cross
    with stop at signal-bar extreme. Source 1h bars. Fixed Pine notional sizing replaced
    by ``order_fraction``. Review 2026-08-20: KC six-bar window uses bars 1–6 ago;
    squeeze width uses prior-bar ATR like Pine ``atr(20)[1]``.
    """

    def __init__(self, config: BbKcSqueezeBreakout8emaFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._kc_ema: float | None = None
        self._ema8: float | None = None
        self._ema21: float | None = None
        self._ema34: float | None = None
        self._ema55: float | None = None
        self._ema89: float | None = None
        self._prev_close: float | None = None
        self._prev_ema8: float | None = None
        self._bb_history: deque[tuple[float, float, float]] = deque(maxlen=7)
        self._kc_history: deque[tuple[float, float, float]] = deque(maxlen=7)
        self._prev_atr: float | None = None
        self._closed_above_bb = False
        self._closed_below_bb = False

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
        actions = self._advance(bar, trade=True)
        if actions is None or self._has_pending():
            return
        long_entry, short_entry, long_exit, short_exit = actions
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_exit and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if short_exit and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
            return
        if short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _bb(self, closes: list[float]) -> tuple[float, float, float]:
        basis = sum(closes) / len(closes)
        dev = float(self.config.bb_std_dev) * _population_stdev(closes)
        return basis, basis + dev, basis - dev

    def _kc(self, close: float, atr_val: float) -> tuple[float, float, float]:
        mid = float(self._kc_ema) if self._kc_ema is not None else close
        rng = float(self.config.kc_mult) * atr_val
        return mid, mid + rng, mid - rng

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr_val = self._atr.update(high, low, close)
        self._closes.append(close)
        self._kc_ema = _ema_next(self._kc_ema, close, int(self.config.kc_length))
        self._ema8 = _ema_next(self._ema8, close, int(self.config.ema_exit_length))
        self._ema21 = _ema_next(self._ema21, close, 21)
        self._ema34 = _ema_next(self._ema34, close, 34)
        self._ema55 = _ema_next(self._ema55, close, 55)
        self._ema89 = _ema_next(self._ema89, close, 89)

        long_entry = short_entry = long_exit = short_exit = False
        if (
            atr_val is not None
            and len(self._closes) == self.config.bb_length
            and self._kc_ema is not None
            and self._ema8 is not None
            and self._ema21 is not None
            and self._ema34 is not None
            and self._ema55 is not None
            and self._ema89 is not None
        ):
            closes = list(self._closes)
            basis, upper_bb, lower_bb = self._bb(closes)
            _, upper_kc, lower_kc = self._kc(close, atr_val)
            self._bb_history.append((basis, upper_bb, lower_bb))
            self._kc_history.append((self._kc_ema, upper_kc, lower_kc))

            if close > upper_bb:
                self._closed_above_bb = True
                self._closed_below_bb = False
            elif close < lower_bb:
                self._closed_below_bb = True
                self._closed_above_bb = False

            if len(self._bb_history) >= 2 and len(self._kc_history) >= 7:
                _, upper_prev, lower_prev = self._bb_history[-2]
                squeeze_ok = True
                if self.config.bb_squeeze_check:
                    prev_atr = self._prev_atr if self._prev_atr is not None else atr_val
                    squeeze_ok = (upper_prev - lower_prev) < prev_atr * float(
                        self.config.bb_squeeze_width
                    )
                kc_ok = True
                if self.config.bb_in_kc_check:
                    lower_squeeze = all(
                        self._bb_history[-offset][1] < self._kc_history[-offset][1]
                        for offset in range(2, 8)
                    )
                    upper_squeeze = all(
                        self._bb_history[-offset][2] > self._kc_history[-offset][2]
                        for offset in range(2, 8)
                    )
                    kc_ok = lower_squeeze or upper_squeeze
                ema_ok = True
                if self.config.ema_trend_check:
                    bullish = (
                        self._closed_above_bb
                        and self._ema8 > self._ema21 > self._ema34 > self._ema55 > self._ema89
                    )
                    bearish = (
                        self._closed_below_bb
                        and self._ema8 < self._ema21 < self._ema34 < self._ema55 < self._ema89
                    )
                    ema_ok = bullish or bearish
                long_entry = self._closed_above_bb and squeeze_ok and kc_ok and ema_ok
                short_entry = self._closed_below_bb and squeeze_ok and kc_ok and ema_ok

            if self._prev_close is not None and self._prev_ema8 is not None:
                long_exit = _crossed_under(self._prev_close, self._prev_ema8, close, self._ema8)
                short_exit = _crossed_over(self._prev_close, self._prev_ema8, close, self._ema8)

        self._prev_close = close
        self._prev_ema8 = self._ema8
        self._prev_atr = atr_val
        return (long_entry, short_entry, long_exit, short_exit) if trade else None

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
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
            emit_order_sizing_rejection(strategy_slug='bb-kc-squeeze-breakout-8ema-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-kc-squeeze-breakout-8ema-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._kc_ema = None
        self._ema8 = None
        self._ema21 = None
        self._ema34 = None
        self._ema55 = None
        self._ema89 = None
        self._prev_close = None
        self._prev_ema8 = None
        self._bb_history.clear()
        self._kc_history.clear()
        self._prev_atr = None
        self._closed_above_bb = False
        self._closed_below_bb = False

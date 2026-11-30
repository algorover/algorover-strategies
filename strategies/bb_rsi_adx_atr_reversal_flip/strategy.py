from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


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

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class BbRsiAdxAtrReversalFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema1_length: PositiveInt = 200
    ema2_length: PositiveInt = 100
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_min_entry: float = 40.0
    rsi_max_entry: float = 60.0
    rsi_min_exit: float = 30.0
    rsi_max_exit: float = 70.0
    adx_max_entry: PositiveFloat = 20.0
    adx_di_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    atr_length: PositiveInt = 14
    atr_lookback: PositiveInt = 7
    atr_multiplier: PositiveFloat = 1.0
    use_structure_stop: bool = True
    warmup_days: PositiveInt = 90


class BbRsiAdxAtrReversalFlip(Strategy):
    """BB band reversal candles with RSI zone, low ADX, and ATR stop flip.

    FMZ index 4933 (Reversal-Trading-Strategy-with-Bollinger-Bands-RSI-ADX-and-ATR.md).
    Pine long on bearish-to-bullish flip near lower band with dual EMA filter, RSI in
    (40, 60), ADX < 20; mirror short; exit on opposite reversal at band, RSI extremes,
    or ATR structure stop. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-20: ADX output matches Pine ``100 * rma(dx)`` scale (no extra x100).
    Managed ``order_fraction`` replaces account-balance sizing and the V3 exposure
    gate includes current equity, filled gross exposure, and reserved opening orders.
    """

    def __init__(self, config: BbRsiAdxAtrReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = max(int(config.bb_length), int(config.ema1_length), int(config.atr_lookback)) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=int(config.atr_lookback) + 2)
        self._highs: deque[float] = deque(maxlen=int(config.atr_lookback) + 2)
        self._ema1 = ExponentialMovingAverage(int(config.ema1_length))
        self._ema2 = ExponentialMovingAverage(int(config.ema2_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._adx_prev_high: float | None = None
        self._adx_prev_low: float | None = None
        self._adx_prev_close: float | None = None
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._stop_long = 0.0
        self._stop_short = 0.0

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
        prior_close = self._prev_close
        prior_open = self._prev_open
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        signals = self._advance(bar, trade=True)
        if signals is None or prior_close is None or prior_open is None:
            return
        if prior_upper is None or prior_lower is None:
            return
        if self._has_pending():
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        upper, lower, rsi, adx = signals["upper"], signals["lower"], signals["rsi"], signals["adx"]

        if is_long and self._stop_long > 0.0 and close < self._stop_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_long = 0.0
            is_long = False
        elif is_short and self._stop_short > 0.0 and close > self._stop_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_short = 0.0
            is_short = False

        long_exit = (
            (close >= upper or prior_close >= prior_upper)
            and close < open_
            and prior_close > prior_open
            and is_long
        ) or rsi < float(self.config.rsi_min_exit) or rsi > float(self.config.rsi_max_exit)
        short_exit = (
            (close <= lower or prior_close <= prior_lower)
            and close > open_
            and prior_close < prior_open
            and is_short
        ) or rsi < float(self.config.rsi_min_exit) or rsi > float(self.config.rsi_max_exit)

        if long_exit and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_long = 0.0
            is_long = False
        elif short_exit and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_short = 0.0
            is_short = False

        ema1 = signals["ema1"]
        ema2 = signals["ema2"]
        flat = not is_long and not is_short
        long_entry = (
            flat
            and (close <= lower or prior_close <= prior_lower)
            and close > open_
            and prior_close < prior_open
            and close > ema1
            and close > ema2
            and float(self.config.rsi_min_entry) < rsi < float(self.config.rsi_max_entry)
            and adx < float(self.config.adx_max_entry)
        )
        short_entry = (
            flat
            and (close >= upper or prior_close >= prior_upper)
            and close < open_
            and prior_close > prior_open
            and close < ema1
            and close < ema2
            and float(self.config.rsi_min_entry) < rsi < float(self.config.rsi_max_entry)
            and adx < float(self.config.adx_max_entry)
        )

        if long_entry:
            atr_val = signals["atr"]
            if atr_val is not None:
                anchor = (
                    min(list(self._lows)[-int(self.config.atr_lookback) :])
                    if self.config.use_structure_stop
                    else close
                )
                self._stop_long = anchor - float(self.config.atr_multiplier) * atr_val
            self._enter(OrderSide.BUY, close)
        elif short_entry:
            atr_val = signals["atr"]
            if atr_val is not None:
                anchor = (
                    max(list(self._highs)[-int(self.config.atr_lookback) :])
                    if self.config.use_structure_stop
                    else close
                )
                self._stop_short = anchor + float(self.config.atr_multiplier) * atr_val
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis + dev, basis - dev

    def _adx(self, high: float, low: float, close: float) -> float | None:
        di_len = int(self.config.adx_di_length)
        adx_len = int(self.config.adx_smooth)
        if (
            self._adx_prev_high is None
            or self._adx_prev_low is None
            or self._adx_prev_close is None
        ):
            self._adx_prev_high = high
            self._adx_prev_low = low
            self._adx_prev_close = close
            return None
        up_move = high - self._adx_prev_high
        down_move = self._adx_prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        tr = max(
            high - low,
            abs(high - self._adx_prev_close),
            abs(low - self._adx_prev_close),
        )
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, di_len)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, di_len)
        self._tr_rma = _rma_step(self._tr_rma, tr, di_len)
        self._adx_prev_high = high
        self._adx_prev_low = low
        self._adx_prev_close = close
        if self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus - minus) / denom
        self._adx_rma = _rma_step(self._adx_rma, dx, adx_len)
        return self._adx_rma

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        self._rsi.update(close)
        atr_val = self._atr.update(high, low, close)
        self._closes.append(close)
        self._lows.append(low)
        self._highs.append(high)
        adx = self._adx(high, low, close)
        bands = self._bands()
        if (
            bands is None
            or not self._ema1.initialized
            or not self._ema2.initialized
            or not self._rsi.initialized
            or adx is None
            or atr_val is None
        ):
            if bands is not None:
                upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            self._prev_open = open_
            self._prev_close = close
            return None

        upper, lower = bands
        result = {
            "upper": upper,
            "lower": lower,
            "rsi": self._rsi.value,
            "adx": adx,
            "atr": atr_val,
            "ema1": float(self._ema1.value),
            "ema2": float(self._ema2.value),
        }
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_open = open_
        self._prev_close = close
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        """Size a new reversal through the shared V3 exposure contract."""
        assert self.instrument is not None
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
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-adx-atr-reversal-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-adx-atr-reversal-flip",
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
        self._lows.clear()
        self._highs.clear()
        self._ema1.reset()
        self._ema2.reset()
        self._rsi.reset()
        self._atr.reset()
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._adx_rma = None
        self._adx_prev_high = None
        self._adx_prev_low = None
        self._adx_prev_close = None
        self._prev_close = None
        self._prev_open = None
        self._prev_upper = None
        self._prev_lower = None
        self._stop_long = 0.0
        self._stop_short = 0.0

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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class _Mfi:
    def __init__(self, length: int) -> None:
        self._length = length
        self._flows: deque[tuple[float, float]] = deque(maxlen=length)
        self._prev_tp: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        tp = (high + low + close) / 3.0
        if self._prev_tp is None:
            self._prev_tp = tp
            return None
        raw = tp * volume
        pos = raw if tp > self._prev_tp else 0.0
        neg = raw if tp < self._prev_tp else 0.0
        self._prev_tp = tp
        self._flows.append((pos, neg))
        if len(self._flows) < self._length:
            return None
        pos_sum = sum(p for p, _ in self._flows)
        neg_sum = sum(n for _, n in self._flows)
        if neg_sum <= 0.0:
            self.value = 100.0
        else:
            ratio = pos_sum / neg_sum
            self.value = 100.0 - 100.0 / (1.0 + ratio)
        return self.value


class BbRsiStochMfiLatchLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 3
    rsi_upper: PositiveFloat = 85.0
    rsi_lower: PositiveFloat = 15.0
    stoch_length: PositiveInt = 10
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    stoch_upper: PositiveFloat = 85.0
    stoch_lower: PositiveFloat = 15.0
    mfi_length: PositiveInt = 14
    mfi_ema_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiStochMfiLatchLong(Strategy):
    """Bollinger latch with RSI, stochastic and MFI trend confirmation.

    FMZ index 3995 (Multi-Indicator-Trend-Divergence-Quantitative-Trading-Strategy.md).
    Sticky flags arm on BB pierce plus RSI/stoch recoveries; buy when all latch with
    rising MFI EMA. Close long on upper BB pierce and RSI cross under 85, or the
    positive entry-relative loss stop.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiStochMfiLatchLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._bb_closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        stoch_len = int(config.stoch_length)
        self._stoch_highs: deque[float] = deque(maxlen=stoch_len)
        self._stoch_lows: deque[float] = deque(maxlen=stoch_len)
        self._stoch_closes: deque[float] = deque(maxlen=stoch_len)
        self._raw_k: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._mfi = _Mfi(int(config.mfi_length))
        self._mfi_ema = ExponentialMovingAverage(int(config.mfi_ema_length))
        self._prev_mfi_ema = 0.0
        self._bb_breakdown = False
        self._rsi_breakout = False
        self._stoch_breakout = False
        self._bb_breakup = False
        self._rsi_breakdown = False
        self._prev_close = 0.0
        self._prev_rsi = 0.0
        self._prev_k = 0.0
        self._prev_lower = 0.0
        self._prev_upper = 0.0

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
        buy_sig, sell_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        average_open_price = self._average_open_price() if is_long else None
        if average_open_price is not None and bar.low.as_double() <= average_open_price * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if buy_sig and not is_long:
            if self._has_pending():
                return
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._bb_closes.append(close)
        basis = upper = lower = None
        if len(self._bb_closes) >= int(self.config.bb_length):
            window = list(self._bb_closes)
            basis = sum(window) / len(window)
            variance = sum((x - basis) ** 2 for x in window) / len(window)
            dev = float(self.config.bb_mult) * sqrt(variance)
            upper = basis + dev
            lower = basis - dev

        self._rsi.update(close)
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        self._stoch_closes.append(close)
        k_val = None
        if len(self._stoch_closes) >= int(self.config.stoch_length):
            hh = max(self._stoch_highs)
            ll = min(self._stoch_lows)
            raw = 0.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
            self._raw_k.append(raw)
            if len(self._raw_k) >= int(self.config.stoch_smooth_k):
                k_val = sum(self._raw_k) / len(self._raw_k)

        mfi_val = self._mfi.update(high, low, close, volume)
        mfi_trend_up = False
        if mfi_val is not None:
            self._mfi_ema.update_raw(mfi_val)
            if self._mfi_ema.initialized:
                mfi_trend_up = float(self._mfi_ema.value) > self._prev_mfi_ema

        buy_sig = sell_sig = False
        if trade and basis is not None and upper is not None and lower is not None and k_val is not None:
            if _crossed_under(self._prev_close, self._prev_lower, close, lower):
                self._bb_breakdown = True
            if _crossed_over(self._prev_rsi, float(self.config.rsi_lower), self._rsi.value, float(self.config.rsi_lower)):
                self._rsi_breakout = True
            if _crossed_over(self._prev_k, float(self.config.stoch_lower), k_val, float(self.config.stoch_lower)):
                self._stoch_breakout = True
            if _crossed_under(self._prev_close, self._prev_upper, close, upper):
                self._bb_breakup = True
            if _crossed_under(self._prev_rsi, float(self.config.rsi_upper), self._rsi.value, float(self.config.rsi_upper)):
                self._rsi_breakdown = True

            if _crossed_under(self._prev_close, self._prev_lower, close, lower):
                self._bb_breakup = False
            if _crossed_over(self._prev_rsi, float(self.config.rsi_lower), self._rsi.value, float(self.config.rsi_lower)):
                self._rsi_breakdown = False
            if _crossed_under(self._prev_close, self._prev_upper, close, upper):
                self._bb_breakdown = False
            if _crossed_under(self._prev_rsi, float(self.config.rsi_upper), self._rsi.value, float(self.config.rsi_upper)):
                self._rsi_breakout = False
            if _crossed_under(self._prev_k, float(self.config.stoch_upper), k_val, float(self.config.stoch_upper)):
                self._stoch_breakout = False

            buy_sig = (
                self._bb_breakdown
                and self._rsi_breakout
                and self._stoch_breakout
                and mfi_trend_up
            )
            sell_sig = self._bb_breakup and self._rsi_breakdown

        if mfi_val is not None and self._mfi_ema.initialized:
            self._prev_mfi_ema = float(self._mfi_ema.value)
        if basis is not None and upper is not None and lower is not None:
            self._prev_lower = lower
            self._prev_upper = upper
        self._prev_close = close
        self._prev_rsi = self._rsi.value
        if k_val is not None:
            self._prev_k = k_val

        if not self._rsi.initialized or basis is None or k_val is None:
            return None
        return buy_sig, sell_sig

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

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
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
                strategy_slug="bb-rsi-stoch-mfi-latch-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-stoch-mfi-latch-long",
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
        self._bb_closes.clear()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._stoch_highs.clear()
        self._stoch_lows.clear()
        self._stoch_closes.clear()
        self._raw_k.clear()
        self._mfi = _Mfi(int(self.config.mfi_length))
        self._mfi_ema.reset()
        self._bb_breakdown = False
        self._rsi_breakout = False
        self._stoch_breakout = False
        self._bb_breakup = False
        self._rsi_breakdown = False

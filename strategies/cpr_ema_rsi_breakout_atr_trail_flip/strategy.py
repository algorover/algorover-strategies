from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


class _PineAtr:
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


class _DailyCpr:
    def __init__(self) -> None:
        self.pivot = 0.0
        self.bc = 0.0
        self.tc = 0.0
        self.ready = False

    def update(self, high: float, low: float, close: float) -> None:
        pivot = (high + low + close) / 3.0
        bc = (high + low) / 2.0
        self.pivot = pivot
        self.bc = bc
        self.tc = pivot + (pivot - bc)
        self.ready = True


class CprEmaRsiBreakoutAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ema_short_length: PositiveInt = 63
    ema_long_length: PositiveInt = 147
    rsi_length: PositiveInt = 98
    atr_length: PositiveInt = 98
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    breakout_buffer_pct: PositiveFloat = 0.001
    atr_trail_mult: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.63
    warmup_days: PositiveInt = 90


class CprEmaRsiBreakoutAtrTrailFlip(Strategy):
    """Daily CPR with EMA cross, RSI filter, breakout and ATR trail flip.

    FMZ index 4270 (Multi-Indicator-Dynamic-Trailing-Stop-Trading-Strategy.md).
    Long when close above top CPR with EMA bullish cross and RSI band, or RSI>80,
    or pivot breakout; short mirrored below bottom CPR. Opposite signal closes;
    ATR trail on entry. Source ``period: 7h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance
    no 7h); indicator lengths rescaled 7h→1h (×7). CPR from daily bars.
    """

    def __init__(self, config: CprEmaRsiBreakoutAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed the measured exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._cpr = _DailyCpr()
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _PineAtr(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._trail_distance = 0.0
        self._trail_offset = 0.0
        self._trail_anchor = 0.0
        self._vol_stop = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {self.signal_bar_type, self.daily_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._cpr.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._cpr.update(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (is_long or is_short) and self._vol_stop > 0.0:
            self._ratchet_trail(high=high, low=low, is_long=is_long)
            if (is_long and low <= self._vol_stop) or (is_short and high >= self._vol_stop):
                self.close_all_positions(trade_id, reduce_only=True)
                self._vol_stop = 0.0
                is_long = is_short = False
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._vol_stop = 0.0
            self._arm_trail(close=close, is_long=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._vol_stop = 0.0
            self._arm_trail(close=close, is_long=False)
            self._enter(OrderSide.SELL, close)
        elif short_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
        elif long_sig and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update(close)
        self._atr.update(high, low, close)
        long_sig = short_sig = False
        if (
            trade
            and self._cpr.ready
            and self._prev_fast is not None
            and self._prev_slow is not None
            and self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
        ):
            fast = float(self._ema_short.value)
            slow = float(self._ema_long.value)
            rsi_val = self._rsi.value
            pivot = self._cpr.pivot
            buffer = float(self.config.breakout_buffer_pct)
            ema_cross_up = self._prev_fast <= self._prev_slow and fast > slow
            ema_cross_dn = self._prev_fast >= self._prev_slow and fast < slow
            long_core = (
                close > self._cpr.tc
                and ema_cross_up
                and rsi_val > 50.0
                and rsi_val < float(self.config.rsi_overbought)
            )
            short_core = (
                close < self._cpr.bc
                and ema_cross_dn
                and rsi_val < 50.0
                and rsi_val > float(self.config.rsi_oversold)
            )
            long_sig = long_core or rsi_val > 80.0 or close > pivot * (1.0 + buffer)
            short_sig = short_core or rsi_val < 20.0 or close < pivot * (1.0 - buffer)
        if self._ema_short.initialized and self._ema_long.initialized:
            self._prev_fast = float(self._ema_short.value)
            self._prev_slow = float(self._ema_long.value)
        return long_sig, short_sig

    def _arm_trail(self, *, close: float, is_long: bool) -> None:
        atr_val = self._atr.value
        if atr_val is None:
            self._vol_stop = 0.0
            return
        mult = float(self.config.atr_trail_mult)
        self._trail_distance = mult * atr_val
        self._trail_offset = self._trail_distance / 2.0
        self._trail_anchor = close
        if is_long:
            self._vol_stop = close - self._trail_distance
        else:
            self._vol_stop = close + self._trail_distance

    def _ratchet_trail(self, *, high: float, low: float, is_long: bool) -> None:
        if self._trail_distance <= 0.0:
            return
        if is_long and high >= self._trail_anchor + self._trail_distance:
            self._trail_anchor = high
            self._vol_stop = max(self._vol_stop, high - self._trail_offset)
        elif not is_long and low <= self._trail_anchor - self._trail_distance:
            self._trail_anchor = low
            self._vol_stop = min(self._vol_stop, low + self._trail_offset)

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
                strategy_slug="cpr-ema-rsi-breakout-atr-trail-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cpr-ema-rsi-breakout-atr-trail-flip", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._prev_fast = self._prev_slow = None
        self._vol_stop = 0.0
        self._trail_distance = 0.0

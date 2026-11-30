from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self._prev_plus_di: float | None = None
        self._prev_minus_di: float | None = None
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        self._prev_plus_di, self._prev_minus_di = self.plus_di, self.minus_di
        self.plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.plus_di + self.minus_di
        dx = abs(self.plus_di - self.minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def crossed_over_plus(self) -> bool:
        if self._prev_plus_di is None or self._prev_minus_di is None:
            return False
        return self._prev_plus_di <= self._prev_minus_di and self.plus_di > self.minus_di

    def crossed_under_plus(self) -> bool:
        if self._prev_plus_di is None or self._prev_minus_di is None:
            return False
        return self._prev_plus_di >= self._prev_minus_di and self.plus_di < self.minus_di

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self._prev_plus_di = None
        self._prev_minus_di = None
        self._initialized = False


class DmiAdxEmaOverlayConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    ema_length: PositiveInt = 26
    adx_buy_min: PositiveFloat = 20.0
    adx_sell_min: PositiveFloat = 25.0
    adx_exit_min: PositiveFloat = 30.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.61
    max_hold_bars: PositiveInt = 42
    warmup_days: PositiveInt = 60


class DmiAdxEmaOverlay(Strategy):
    """DMI cross with ADX gates and custom EMA overlay exits.

    FMZ index 3138 — Overlay-Trend-Signals-Strategy.md. Long on DI+ crossing
    above DI- with ADX > 20 and close above custom ``my_ema``; short on DI-
    crossing above DI+ with ADX > 25 and close below EMA. Stops when DI crosses
    back with ADX > 30. One entry per cycle until exit resets state. Bar TF:
    source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: DmiAdxEmaOverlayConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _DmiAdx(int(config.di_length), int(config.adx_smooth))
        self._ema: float | None = None
        self._in_long_cycle = False
        self._in_short_cycle = False
        self._long_exit_armed = False
        self._short_exit_armed = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        ema = self._advance(bar)
        flat = self.portfolio.is_flat(self.config.instrument_id)
        self._held_bars = 0 if flat else self._held_bars + 1
        if self._exit_pending or self._held_bars >= self.config.max_hold_bars:
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if not flat:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
                self._in_long_cycle = self._in_short_cycle = False
                self._long_exit_armed = self._short_exit_armed = False
            return
        if ema is None or not self._dmi.initialized:
            return

        close = bar.close.as_double()
        adx = self._dmi.adx
        buy_cross = self._dmi.crossed_over_plus()
        sell_cross = self._dmi.crossed_under_plus()
        buy_exit_cross = self._dmi.crossed_under_plus()
        sell_exit_cross = self._dmi.crossed_over_plus()

        buy_signal = buy_cross and adx > self.config.adx_buy_min and close > ema and not self._in_long_cycle
        sell_signal = (
            sell_cross
            and adx > self.config.adx_sell_min
            and close < ema
            and not self._in_short_cycle
        )
        long_exit = buy_exit_cross and adx > self.config.adx_exit_min and self._in_long_cycle
        short_exit = sell_exit_cross and adx > self.config.adx_exit_min and self._in_short_cycle

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._has_pending():
            if (long_exit and is_long) or (short_exit and is_short):
                self._exit_pending = True
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if buy_signal:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long and not self._enter(OrderSide.BUY, close):
                return
            self._in_long_cycle = True
            self._in_short_cycle = False
            self._long_exit_armed = False
            self._short_exit_armed = False

        if sell_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short and not self._enter(OrderSide.SELL, close):
                return
            self._in_short_cycle = True
            self._in_long_cycle = False
            self._short_exit_armed = False
            self._long_exit_armed = False

        if long_exit and self._in_long_cycle and not self._long_exit_armed:
            short_sig_active = sell_cross and adx > self.config.adx_sell_min and close < ema
            if not short_sig_active:
                if is_long:
                    self._exit_pending = True
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._in_long_cycle = False
                self._long_exit_armed = True

        if short_exit and self._in_short_cycle and not self._short_exit_armed:
            long_sig_active = buy_cross and adx > self.config.adx_buy_min and close > ema
            if not long_sig_active:
                if is_short:
                    self._exit_pending = True
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._in_short_cycle = False
                self._short_exit_armed = True

    def _advance(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._dmi.update(high, low, close)
        alpha = 2.0 / (int(self.config.ema_length) + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
        if not self._dmi.initialized:
            return None
        return self._ema

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return True
        return False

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
                strategy_slug="dmi-adx-ema-overlay", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dmi-adx-ema-overlay", instrument_id=str(self.config.instrument_id),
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
        self._held_bars = 0
        self._exit_pending = False
        self._dmi.reset()
        self._ema = None
        self._in_long_cycle = False
        self._in_short_cycle = False
        self._long_exit_armed = False
        self._short_exit_armed = False

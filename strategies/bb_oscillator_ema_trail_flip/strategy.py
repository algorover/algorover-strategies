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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbOscillatorEmaTrailFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bbo_length: PositiveInt = 65
    bbo_ma_length: PositiveInt = 30
    trail_activation_pct: PositiveFloat = 0.0005
    trail_offset_pct: PositiveFloat = 0.005
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 60
    warmup_days: PositiveInt = 90


class BbOscillatorEmaTrailFlip(Strategy):
    """CCT Bollinger-band oscillator EMA cross flips with trailing stop exit.

    FMZ index 3376 (Trend-Following-Strategy-Based-on-Bollinger-Band-Oscillator.md).
    ``bbo = 100*(close + 2*stdev - sma)/(4*stdev)``; long/short on ``crossover`` /
    ``crossunder`` vs ``ema(bbo, 30)``. Pine enables only trailing exit
    (``trail_points=10``, ``trail_offset=100`` price points) — converted to
    ``trail_activation_pct`` / ``trail_offset_pct`` vs entry. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbOscillatorEmaTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bbo_length)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._bbo_ema = ExponentialMovingAverage(int(config.bbo_ma_length))
        self._prev_bbo: float | None = None
        self._prev_ema: float | None = None
        self._entry_price = 0.0
        self._extreme_price = 0.0
        self._trail_stop_price = 0.0
        self._trailing_active = False
        self._side: OrderSide | None = None
        self._bars_in_position = 0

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
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._bars_in_position += 1
            hard_or_time_exit = self._risk_exit_hit(close, is_long=is_long, is_short=is_short)
            trail_exit = self._update_trail(close, high, low) and self._trail_stop_hit(bar)
            if hard_or_time_exit or trail_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
                return
        elif self._side is not None:
            self._reset_trade()
        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _bbo(self) -> float | None:
        length = int(self.config.bbo_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        sma = sum(window) / length
        stdev = sqrt(sum((x - sma) ** 2 for x in window) / length)
        if stdev <= 0.0:
            return None
        close = window[-1]
        return 100.0 * (close + 2.0 * stdev - sma) / (4.0 * stdev)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_bbo = self._prev_bbo
        prev_ema = self._prev_ema
        self._closes.append(close)
        bbo = self._bbo()
        if bbo is None:
            return None
        self._bbo_ema.update_raw(bbo)
        if not self._bbo_ema.initialized or prev_bbo is None or prev_ema is None:
            self._prev_bbo = bbo
            self._prev_ema = float(self._bbo_ema.value)
            return None
        ema = float(self._bbo_ema.value)
        long_sig = _crossed_over(prev_bbo, prev_ema, bbo, ema)
        short_sig = _crossed_under(prev_bbo, prev_ema, bbo, ema)
        self._prev_bbo = bbo
        self._prev_ema = ema
        if not trade:
            return None
        return long_sig, short_sig

    def _update_trail(self, close: float, high: float, low: float) -> bool:
        if self._side is None:
            return False
        activation = float(self.config.trail_activation_pct)
        offset = float(self.config.trail_offset_pct)
        if self._side == OrderSide.BUY:
            self._extreme_price = max(self._extreme_price, high)
            if not self._trailing_active and self._extreme_price >= self._entry_price * (1.0 + activation):
                self._trailing_active = True
            if self._trailing_active:
                self._trail_stop_price = max(
                    self._trail_stop_price,
                    self._extreme_price * (1.0 - offset),
                )
            return True
        self._extreme_price = min(self._extreme_price, low)
        if not self._trailing_active and self._extreme_price <= self._entry_price * (1.0 - activation):
            self._trailing_active = True
        if self._trailing_active:
            stop = self._extreme_price * (1.0 + offset)
            self._trail_stop_price = stop if self._trail_stop_price == 0.0 else min(self._trail_stop_price, stop)
        return True

    def _trail_stop_hit(self, bar: Bar) -> bool:
        if not self._trailing_active or self._trail_stop_price <= 0.0:
            return False
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._side == OrderSide.BUY:
            return low <= self._trail_stop_price
        return high >= self._trail_stop_price

    def _risk_exit_hit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        stop_hit = (
            (is_long and close <= self._entry_price * (1.0 - stop_fraction))
            or (is_short and close >= self._entry_price * (1.0 + stop_fraction))
        )
        return stop_hit or self._bars_in_position >= int(self.config.max_hold_bars)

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
        self._side = side
        self._entry_price = price
        self._extreme_price = price
        self._trail_stop_price = 0.0
        self._trailing_active = False
        self._bars_in_position = 0

    def _reset_trade(self) -> None:
        self._side = None
        self._entry_price = 0.0
        self._extreme_price = 0.0
        self._trail_stop_price = 0.0
        self._trailing_active = False
        self._bars_in_position = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        # Opening orders use current equity plus filled and reserved exposure; exits use the actual position.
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
            emit_order_sizing_rejection(
                strategy_slug="bb-oscillator-ema-trail-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-oscillator-ema-trail-flip",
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
        self._bbo_ema.reset()
        self._prev_bbo = None
        self._prev_ema = None
        self._reset_trade()

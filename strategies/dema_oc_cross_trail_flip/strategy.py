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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Ema:
    """Pine ``ta.ema``: SMA seed then exponential."""

    def __init__(self, length: int) -> None:
        self.length = int(length)
        self._pending: list[float] = []
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * src + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class _Dema:
    """Pine DEMA: ``2 * ema(src) - ema(ema(src))``."""

    def __init__(self, length: int) -> None:
        self._ema1 = _Ema(length)
        self._ema2 = _Ema(length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        e1 = self._ema1.update(src)
        if e1 is None:
            return None
        e2 = self._ema2.update(e1)
        if e2 is None:
            return None
        self.value = 2.0 * e1 - e2
        return self.value

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()
        self.value = None


class DemaOcCrossTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 14
    use_trailing_stop: bool = True
    trail_activation_pct: PositiveFloat = 0.5
    trail_offset_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.35
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 90


class DemaOcCrossTrailFlip(Strategy):
    """DEMA(close) vs DEMA(open) crossover flip with percent trailing stop.

    FMZ index 4559 (开放收盘交叉移动平均线趋势追踪策略Open-Close-Cross-Moving-Average-Trend-Following-Strategy.md).
    Executable Pine: ``crossover(closeSeries, openSeries)`` long and ``crossunder``
    short; default ``useMA=true`` / ``basisType=DEMA`` / ``basisLen=14``. Alternate
    ``request.security`` resolution ``120`` (2h) with chart ``period: 1d`` maps to
    ``2-HOUR-LAST-EXTERNAL``. Pine ``trail_points=200`` / ``trail_offset=400``
    converted to percent of price (B-class points vs crypto perps). Opposite-cross
    ``strategy.exit`` is redundant with ``strategy.entry`` reverse. ``order_fraction``
    replaces Pine default sizing.
    """

    def __init__(self, config: DemaOcCrossTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._reverse_side = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.ma_period)
        self._close_ma = _Dema(period)
        self._open_ma = _Dema(period)
        self._prev_close_ma: float | None = None
        self._prev_open_ma: float | None = None
        self._exit_pending = False
        self._entry_price = 0.0
        self._trail_active = False
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_stop = 0.0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        self._held_bars = self._held_bars + 1 if is_long or is_short else 0
        hit = False
        if self.config.use_trailing_stop:
            hit = (is_long and self._trail_hit_long(high, low, close)) or (
                is_short and self._trail_hit_short(high, low, close)
            )
        if self._exit_pending or hit or self._held_bars >= self.config.max_hold_bars:
            self._exit_pending = True
            self.cancel_all_orders(trade_id)
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
                self._entry_price = 0.0
                self._reset_trail()
            return

        if self._has_pending():
            return
        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        if is_long or is_short:
            if (is_long and side == OrderSide.SELL) or (is_short and side == OrderSide.BUY):
                self._reverse_side = side
                self._exit_pending = True
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        side = self._reverse_side or side
        if side is not None and self._enter(side, close):
            self._reverse_side = None
            self._entry_price = close
            self._reset_trail()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close_ma = self._close_ma.update(bar.close.as_double())
        open_ma = self._open_ma.update(bar.open.as_double())
        long_sig = short_sig = False
        if (
            trade
            and close_ma is not None
            and open_ma is not None
            and self._prev_close_ma is not None
            and self._prev_open_ma is not None
        ):
            long_sig = _crossed_over(self._prev_close_ma, self._prev_open_ma, close_ma, open_ma)
            short_sig = _crossed_under(self._prev_close_ma, self._prev_open_ma, close_ma, open_ma)
        if close_ma is not None:
            self._prev_close_ma = close_ma
        if open_ma is not None:
            self._prev_open_ma = open_ma
        return long_sig, short_sig

    def _trail_hit_long(self, high: float, low: float, close: float) -> bool:
        activation = self._entry_price * (1.0 + float(self.config.trail_activation_pct) / 100.0)
        if high >= activation:
            self._trail_active = True
        if not self._trail_active:
            return False
        offset = close * float(self.config.trail_offset_pct) / 100.0
        self._trail_peak = max(self._trail_peak, high) if self._trail_peak > 0.0 else high
        self._trail_stop = max(self._trail_stop, self._trail_peak - offset)
        return self._trail_stop > 0.0 and low <= self._trail_stop

    def _trail_hit_short(self, high: float, low: float, close: float) -> bool:
        activation = self._entry_price * (1.0 - float(self.config.trail_activation_pct) / 100.0)
        if low <= activation:
            self._trail_active = True
        if not self._trail_active:
            return False
        offset = close * float(self.config.trail_offset_pct) / 100.0
        if self._trail_floor <= 0.0:
            self._trail_floor = low
        else:
            self._trail_floor = min(self._trail_floor, low)
        candidate = self._trail_floor + offset
        self._trail_stop = candidate if self._trail_stop == 0.0 else min(self._trail_stop, candidate)
        return self._trail_stop > 0.0 and high >= self._trail_stop

    def _reset_trail(self) -> None:
        self._trail_active = False
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_stop = 0.0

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
                strategy_slug="dema-oc-cross-trail-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-oc-cross-trail-flip", instrument_id=str(self.config.instrument_id),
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
        self._reverse_side = None
        self._close_ma.reset()
        self._open_ma.reset()
        self._prev_close_ma = None
        self._prev_open_ma = None
        self._exit_pending = False
        self._entry_price = 0.0
        self._reset_trail()

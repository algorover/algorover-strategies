from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-rsi-adx-atr-trail-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value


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


class _PineAdxDm:
    """Pine literal ADX from raw DM RMA without TR normalization."""

    def __init__(self, length: int) -> None:
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low = high, low
            return
        plus_dm = max(high - self._prev_high, 0.0)
        minus_dm = max(self._prev_low - low, 0.0)
        self._prev_high, self._prev_low = high, low
        di_plus = self._plus.update(plus_dm)
        di_minus = self._minus.update(minus_dm)
        if di_plus is None or di_minus is None:
            return
        denom = di_plus + di_minus
        dx = 0.0 if denom == 0.0 else 100.0 * abs(di_plus - di_minus) / denom
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class EmaCrossRsiAdxAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 38
    rsi_length: PositiveInt = 11
    adx_length: PositiveInt = 11
    atr_length: PositiveInt = 11
    adx_threshold: PositiveFloat = 20.0
    atr_stop_mult: PositiveFloat = 2.5
    atr_take_profit_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossRsiAdxAtrTrailFlip(Strategy):
    """EMA cross with RSI midpoint and ADX filter, ATR bracket and trail.

    FMZ index 4269 (Multi-Indicator-Dynamic-Trend-Following-Trading-Strategy.md).
    Long on ``crossover(close, ema)`` with RSI>50 and ADX>threshold; short on
    ``crossunder`` with RSI<50. ``strategy.exit`` ATR stop/limit plus trail distance.
    Source ``period: 45m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 45m); lengths
    rescaled 45→60m (×0.75).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the source notional fraction of
    account balance). An opposite signal, or a signal on a take-profit bar, closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with no
    pending orders. A stop/trail breach cancels open orders and closes reduce-only through a
    persistent latch with no entry until flat. A position without armed brackets (e.g. after
    a restart) rebuilds them from the actual average entry price and current ATR, or is
    closed through the latch when that is impossible.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop exit latch and restart bracket rebuild.
    """

    def __init__(self, config: EmaCrossRsiAdxAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._adx = _PineAdxDm(int(config.adx_length))
        self._atr = _PineAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_distance = 0.0
        self._trail_anchor = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        trade_id = self.config.instrument_id
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        pending = self._has_pending()
        stop_hit = False
        take_profit_hit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not pending and not self._restore_brackets(is_long):
                stop_hit = True
            elif self._stop_price > 0.0:
                self._ratchet_trail(high=high, low=low, is_long=is_long)
                stop_hit = self._stop_hit(high=high, low=low, is_long=is_long)
                take_profit_hit = not stop_hit and self._take_profit_hit(
                    high=high, low=low, is_long=is_long,
                )
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            pending = False
        if take_profit_hit:
            self._clear_brackets()
            is_long = is_short = False
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if in_position and (take_profit_hit or (side is not None and not pending)):
            # Close first; the replacement entry opens only once actually flat.
            if side is not None and not pending:
                self._clear_brackets()
                self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is None or pending:
            return
        self._open(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        atr_val = self._atr.value
        if atr_val is None or not self._enter(side, price):
            return
        self._arm_brackets(long=side == OrderSide.BUY, entry=price, atr_val=atr_val)

    def _restore_brackets(self, is_long: bool) -> bool:
        """Rebuild missing brackets (e.g. after a restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the caller
        fails closed through the exit latch.
        """
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = max((float(p.avg_px_open) for p in positions), default=0.0)
        atr_val = self._atr.value
        if entry <= 0.0 or atr_val is None:
            return False
        self._arm_brackets(long=is_long, entry=entry, atr_val=atr_val)
        return self._stop_price > 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema.update_raw(close)
        self._rsi.update(close)
        self._adx.update(high, low)
        self._atr.update(high, low, close)
        long_sig = short_sig = False
        if (
            trade
            and self._prev_close is not None
            and self._prev_ema is not None
            and self._ema.initialized
            and self._rsi.initialized
            and self._adx.initialized
            and self._atr.value is not None
        ):
            ema_val = float(self._ema.value)
            adx_ok = self._adx.adx > float(self.config.adx_threshold)
            long_sig = (
                self._prev_close <= self._prev_ema
                and close > ema_val
                and self._rsi.value > 50.0
                and adx_ok
            )
            short_sig = (
                self._prev_close >= self._prev_ema
                and close < ema_val
                and self._rsi.value < 50.0
                and adx_ok
            )
        self._prev_close = close
        self._prev_ema = float(self._ema.value) if self._ema.initialized else None
        return long_sig, short_sig

    def _arm_brackets(self, *, long: bool, entry: float, atr_val: float) -> None:
        stop_mult = float(self.config.atr_stop_mult)
        tp_mult = float(self.config.atr_take_profit_mult)
        self._trail_distance = stop_mult * atr_val
        if long:
            self._stop_price = entry - self._trail_distance
            self._take_profit_price = entry + tp_mult * atr_val
            self._trail_anchor = entry
        else:
            self._stop_price = entry + self._trail_distance
            self._take_profit_price = entry - tp_mult * atr_val
            self._trail_anchor = entry

    def _ratchet_trail(self, *, high: float, low: float, is_long: bool) -> None:
        if self._trail_distance <= 0.0:
            return
        if is_long and high > self._trail_anchor:
            self._trail_anchor = high
            self._stop_price = max(self._stop_price, high - self._trail_distance)
        elif not is_long and low < self._trail_anchor:
            self._trail_anchor = low
            self._stop_price = min(self._stop_price, low + self._trail_distance)

    def _stop_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _take_profit_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        return high >= self._take_profit_price if is_long else low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_distance = 0.0
        self._trail_anchor = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = self._prev_ema = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

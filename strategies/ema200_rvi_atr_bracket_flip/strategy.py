from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._pending.append(value)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + value) / self._length
        return self.value


STRATEGY_SLUG = "ema200-rvi-atr-bracket-flip"


class Ema200RviAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 200
    rvi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema200RviAtrBracketFlip(Strategy):
    """EMA 20/200 crossover with RVI sign filter and ATR brackets.

    FMZ index 4262 (Multi-Indicator-Crossover-Dynamic-Strategy-System-A-Quantitative-Trading-Model-Based-on-EMA-RVI-and-Trading-Signals.md).
    Long on ``crossover(ema20, ema200)`` with ``rvi > 0``; short on crossunder
    with ``rvi < 0``. Pine demo ``simulated_vi_manchu_signal`` random placeholder
    is omitted. Entry brackets use ``avg_price ± atr*mult`` as written in Pine
    for both directions. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    2026-08-19: fix short bracket hit mapping for symmetric Pine levels.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite signal closes reduce-only first
    and opens in ``on_position_closed`` only when flat with no pending orders. A
    bracket hit cancels open orders and closes reduce-only, latching until flat with
    nothing pending. After a restart missing brackets are rebuilt from
    ``avg_px_open`` with the current ATR; without a strategy position record or a
    ready ATR the position is latch-closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip and bracket exit latch.
    """

    def __init__(self, config: Ema200RviAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rvi_up = _WilderRma(int(config.rvi_length))
        self._rvi_down = _WilderRma(int(config.rvi_length))
        self.atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(bar=data, manage=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Restart: rebuild missing brackets from avg_px_open, else fail-safe latch close.
        unprotected = in_position and not self._exit_pending and not self._restore_brackets()
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)

        long_sig, short_sig = self._advance(bar=bar, manage=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or bracket_hit or unprotected:
            if bracket_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)
        self._set_brackets(entry=price)

    def _advance(self, *, bar: Bar, manage: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        delta = 0.0 if self._prev_close is None else close - self._prev_close
        self._prev_close = close
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self.atr.update_raw(high, low, close)

        long_sig = short_sig = False
        if self._ema_fast.initialized and self._ema_slow.initialized:
            up = self._rvi_up.update(delta)
            down = self._rvi_down.update(abs(delta))
            prev_fast = self._prev_fast
            prev_slow = self._prev_slow
            fast_val = float(self._ema_fast.value)
            slow_val = float(self._ema_slow.value)
            if up is not None and down is not None and down != 0.0 and prev_fast is not None and prev_slow is not None:
                rvi = up / down
                long_sig = prev_fast <= prev_slow and fast_val > slow_val and rvi > 0.0
                short_sig = prev_fast >= prev_slow and fast_val < slow_val and rvi < 0.0
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float) -> None:
        atr_val = float(self.atr.value) if self.atr.initialized else 0.0
        offset = float(self.config.atr_multiplier) * atr_val
        self._stop_price = entry - offset
        self._take_profit_price = entry + offset

    def _restore_brackets(self) -> bool:
        """Rebuild missing brackets from ``avg_px_open`` and current ATR; False = latch."""
        if self._stop_price > 0.0 and self._take_profit_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self.atr.initialized:
            return False
        avg_px = float(positions[0].avg_px_open or 0.0)
        if avg_px <= 0.0:
            return False
        self._set_brackets(entry=avg_px)
        return self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        # stop=entry-offset, tp=entry+offset for both sides; bar extremes map to
        # long SL/TP or mirrored short TP/SL respectively.
        return low <= self._stop_price or high >= self._take_profit_price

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rvi_up = _WilderRma(int(self.config.rvi_length))
        self._rvi_down = _WilderRma(int(self.config.rvi_length))
        self.atr.reset()
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "ema-sma-strength-atr-trail-long"


class EmaSmaStrengthAtrTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    buy_fast_ema_length: PositiveInt = 12
    buy_slow_sma_length: PositiveInt = 54
    buy_strength_threshold: PositiveFloat = 52.0
    sell_fast_ema_length: PositiveInt = 18
    sell_slow_sma_length: PositiveInt = 55
    sell_strength_threshold: PositiveFloat = 100.0
    stop_ema_length: PositiveInt = 6
    range_sma_length: PositiveInt = 15
    atr_multiplier: PositiveFloat = 8.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSmaStrengthAtrTrailLong(Strategy):
    """EMA/SMA strength crossover long with EMA-ATR trailing stop exit.

    FMZ index 5087 (Moving-Average-Trailing-Stop-Strategy.md). Buy on
    ``crossover(ema12, sma54)`` with EMA slope strength > 52; exit on
    ``crossunder(ema18, sma55)`` with strength < -100 or when EMA6 drops below
    the ratcheting ``ema6 - 8*sma(range,15)`` stop. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-20: ratchet trailing stop before stop-line exit check.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The EMA-ATR trailing stop is kept; because it is measured on
    EMA6 rather than price and can sit far below entry, an added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price. Every exit latches (cancel open orders, keep closing
    reduce-only) until actually flat with nothing pending. After a restart the trailing
    stop is rebuilt from the current EMA/range and the percent stop from ``avg_px_open``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and restart stop rebuild.
    """

    def __init__(self, config: EmaSmaStrengthAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.buy_fast_ema_length >= config.buy_slow_sma_length:
            raise ValueError("buy_fast_ema_length must be less than buy_slow_sma_length")
        if config.sell_fast_ema_length >= config.sell_slow_sma_length:
            raise ValueError("sell_fast_ema_length must be less than sell_slow_sma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._buy_fast = ExponentialMovingAverage(int(config.buy_fast_ema_length))
        self._buy_slow = SimpleMovingAverage(int(config.buy_slow_sma_length))
        self._sell_fast = ExponentialMovingAverage(int(config.sell_fast_ema_length))
        self._sell_slow = SimpleMovingAverage(int(config.sell_slow_sma_length))
        self._stop_ema = ExponentialMovingAverage(int(config.stop_ema_length))
        self._range_window: deque[float] = deque(maxlen=int(config.range_sma_length))
        self._prev_buy_fast: float | None = None
        self._prev_buy_slow: float | None = None
        self._prev_sell_fast: float | None = None
        self._prev_sell_slow: float | None = None
        self._prev_buy_fast_for_strength: float | None = None
        self._prev_sell_fast_for_strength: float | None = None
        self._trail_stop = 0.0
        self._exit_pending = False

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

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        enter_long, exit_long = self._advance(bar, trade=True)

        if is_long and not self._exit_pending:
            if self._trail_stop > 0.0:
                self._ratchet_trail_stop()
            else:
                # Restart or lost state: rebuild the trailing stop from current values.
                self._init_trail_stop()
            if self._trail_stop > 0.0 and self._stop_ema.initialized:
                stop_ema = float(self._stop_ema.value)
                if stop_ema < self._trail_stop:
                    exit_long = True

        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending():
            return

        if exit_long and is_long:
            self._latch_exit(True)
        elif enter_long and not is_long and self._is_flat():
            if self._enter(OrderSide.BUY, close):
                self._init_trail_stop()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._trail_stop = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._range_window.append(high - low)
        self._stop_ema.update_raw(close)

        prev_buy_fast = self._prev_buy_fast
        prev_buy_slow = self._prev_buy_slow
        prev_sell_fast = self._prev_sell_fast
        prev_sell_slow = self._prev_sell_slow
        prev_buy_strength = self._prev_buy_fast_for_strength
        prev_sell_strength = self._prev_sell_fast_for_strength

        self._buy_fast.update_raw(close)
        self._buy_slow.update_raw(close)
        self._sell_fast.update_raw(close)
        self._sell_slow.update_raw(close)

        enter_long = exit_long = False
        if trade and self._buy_fast.initialized and self._buy_slow.initialized:
            buy_fast = float(self._buy_fast.value)
            buy_slow = float(self._buy_slow.value)
            sell_fast = float(self._sell_fast.value)
            sell_slow = float(self._sell_slow.value)
            if (
                prev_buy_fast is not None
                and prev_buy_slow is not None
                and prev_buy_strength is not None
                and prev_buy_strength != 0.0
            ):
                buy_strength = 10000.0 * (buy_fast - prev_buy_strength) / prev_buy_strength
                cross_up = prev_buy_fast <= prev_buy_slow and buy_fast > buy_slow
                enter_long = cross_up and buy_strength > float(self.config.buy_strength_threshold)
            if (
                prev_sell_fast is not None
                and prev_sell_slow is not None
                and prev_sell_strength is not None
                and prev_sell_strength != 0.0
            ):
                sell_strength = 10000.0 * (sell_fast - prev_sell_strength) / prev_sell_strength
                cross_down = prev_sell_fast >= prev_sell_slow and sell_fast < sell_slow
                exit_long = (
                    cross_down and sell_strength < -float(self.config.sell_strength_threshold)
                )
            self._prev_buy_fast = buy_fast
            self._prev_buy_slow = buy_slow
            self._prev_sell_fast = sell_fast
            self._prev_sell_slow = sell_slow
            self._prev_buy_fast_for_strength = buy_fast
            self._prev_sell_fast_for_strength = sell_fast
        elif self._buy_fast.initialized and self._buy_slow.initialized:
            self._prev_buy_fast = float(self._buy_fast.value)
            self._prev_buy_slow = float(self._buy_slow.value)
            self._prev_sell_fast = float(self._sell_fast.value)
            self._prev_sell_slow = float(self._sell_slow.value)
            self._prev_buy_fast_for_strength = float(self._buy_fast.value)
            self._prev_sell_fast_for_strength = float(self._sell_fast.value)
        return enter_long, exit_long

    def _range_avg(self) -> float:
        if not self._range_window:
            return 0.0
        return sum(self._range_window) / len(self._range_window)

    def _init_trail_stop(self) -> None:
        if not self._stop_ema.initialized:
            return
        stop_ema = float(self._stop_ema.value)
        atr = self._range_avg()
        self._trail_stop = stop_ema - float(self.config.atr_multiplier) * atr

    def _ratchet_trail_stop(self) -> None:
        if not self._stop_ema.initialized or self._trail_stop <= 0.0:
            return
        stop_ema = float(self._stop_ema.value)
        atr = self._range_avg()
        delta = float(self.config.atr_multiplier) * atr
        if stop_ema > self._trail_stop + delta:
            self._trail_stop = stop_ema - delta

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._buy_fast.reset()
        self._buy_slow.reset()
        self._sell_fast.reset()
        self._sell_slow.reset()
        self._stop_ema.reset()
        self._range_window.clear()
        self._prev_buy_fast = None
        self._prev_buy_slow = None
        self._prev_sell_fast = None
        self._prev_sell_slow = None
        self._prev_buy_fast_for_strength = None
        self._prev_sell_fast_for_strength = None
        self._trail_stop = 0.0
        self._exit_pending = False

from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-pct-trail-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SmaCrossPctTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 10
    slow_sma_length: PositiveInt = 20
    trail_stop_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossPctTrailFlip(Strategy):
    """SMA 10/20 cross flip with close-ratchet percent trailing stop.

    FMZ index 4943 (百分比追踪止损策略Percent-Trailing-Stop-Loss-Strategy.md).
    Long on ``crossover(sma(close,10), sma(close,20))``; short on crossunder;
    while open ratchet ``close * (1 ± trail_stop_pct/100)`` via ``max``/``min``
  (Pine uses current close, not peak/trough). Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The trailing stop is re-seeded from the current close after a restart, so its initial
    distance is also enforced from the actual average fill (``avg_px_open``) as the loss
    exit: a completed-bar breach of ``trail_stop_pct`` from the fill cancels open orders
    and closes reduce-only through a persistent latch until flat with nothing pending; a
    position without a strategy record is closed the same way. The close ratchet closes
    reduce-only. A flip closes first and opens the new side only after
    ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: SmaCrossPctTrailFlipConfig) -> None:
        super().__init__(config)
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.trail_stop_pct < 100.0:
            raise ValueError("trail_stop_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._long_trail_stop = 0.0
        self._short_trail_stop = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trail_frac = float(self.config.trail_stop_pct) / 100.0
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            self._long_trail_stop = 0.0
            self._short_trail_stop = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if is_long:
            stop_value = close * (1.0 - trail_frac)
            self._long_trail_stop = (
                stop_value
                if self._long_trail_stop <= 0.0
                else max(stop_value, self._long_trail_stop)
            )
            if low <= self._long_trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._long_trail_stop = 0.0
                is_long = self.portfolio.is_net_long(trade_id)
        if is_short:
            stop_value = close * (1.0 + trail_frac)
            self._short_trail_stop = (
                stop_value
                if self._short_trail_stop <= 0.0
                else min(stop_value, self._short_trail_stop)
            )
            if high >= self._short_trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._short_trail_stop = 0.0
                is_short = self.portfolio.is_net_short(trade_id)

        if self._has_pending():
            return
        if buy_sig and not is_long:
            self._short_trail_stop = 0.0
            self._long_trail_stop = close * (1.0 - trail_frac)
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif sell_sig and not is_short:
            self._long_trail_stop = 0.0
            self._short_trail_stop = close * (1.0 + trail_frac)
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        buy_sig = sell_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            if self._prev_fast is not None and self._prev_slow is not None:
                buy_sig = _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
                sell_sig = _crossed_under(self._prev_fast, self._prev_slow, fast, slow)
        if self._fast.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return buy_sig, sell_sig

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.trail_stop_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._long_trail_stop = 0.0
        self._short_trail_stop = 0.0
        self._exit_pending = False
        self._deferred_entry = None

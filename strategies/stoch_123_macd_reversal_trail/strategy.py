from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-123-macd-reversal-trail"


class _MacdSmaSignal:
    """Pine MACD with SMA signal line and sticky directional state."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal_period = signal
        self._macd_values: deque[float] = deque(maxlen=signal)
        self.macd = 0.0
        self.signal = 0.0
        self.pos = 0
        self._initialized = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = self._fast.value - self._slow.value
        self._macd_values.append(self.macd)
        if len(self._macd_values) < self._signal_period:
            return
        self.signal = sum(self._macd_values) / self._signal_period
        if self.signal < self.macd:
            self.pos = 1
        elif self.signal > self.macd:
            self.pos = -1
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._macd_values.clear()
        self.macd = self.signal = 0.0
        self.pos = 0
        self._initialized = False


class Stoch123MacdReversalTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 100
    stoch_k_smooth: PositiveInt = 1
    stoch_d_length: PositiveInt = 2
    stoch_level: PositiveFloat = 1.0
    macd_fast: PositiveInt = 10
    macd_slow: PositiveInt = 19
    macd_signal: PositiveInt = 24
    stop_loss_pct: PositiveFloat = 10.0
    trail_trigger_pct: PositiveFloat = 10.0
    trail_offset_pct: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Stoch123MacdReversalTrail(Strategy):
    """123 reversal stoch pattern plus MACD state combo with percent trailing stop.

    FMZ index 2960 — Reversal-Trading-Strategy-Based-on-Stochastic-and-MACD-Indicators.md.
    Executable Pine (not the 20/80 narrative): Reversal123 uses a three-close hinge,
    ``sma(stoch,1)`` vs ``sma(k,2)``, and ``Level=1``; MACD uses EMA fast/slow with
    SMA signal; entries require both legs aligned. Trailing stop ratchets after the
    trigger percent is touched on bar high/low. The managed ``order_fraction`` replaces
    Pine leverage/equity sizing.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. A stop breach
    cancels open orders and latches reduce-only closes until flat with nothing pending;
    after a restart the source stop is rebuilt from the actual average entry, and a
    position without a strategy position record is closed.
    """

    def __init__(self, config: Stoch123MacdReversalTrailConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.stoch_d_length),
            int(config.stoch_k_smooth),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._macd = _MacdSmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._closes: deque[float] = deque(maxlen=3)
        self._reversal_pos = 0
        self._stop_price = 0.0
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        ready = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._stop_price = self._entry_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not ready or self._has_pending():
            return

        possig = self._combined_signal()
        closing = in_position and (
            possig == 0 or (is_long and possig == -1) or (is_short and possig == 1)
        )
        side = None
        if possig == 1 and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif possig == -1 and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if closing or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            self._stop_price = self._entry_price = 0.0
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close, high if side == OrderSide.BUY else low)
        elif is_long:
            self._refresh_long_stop(high)
        elif is_short:
            self._refresh_short_stop(low)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent/trailing stop; rebuilt from the actual average entry after a restart."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            if self._stop_price <= 0.0 or self._stop_price >= 1.0e12:
                self._stop_price = entry * (1.0 - sl)
                self._entry_price = entry
            return low <= self._stop_price
        if self._stop_price <= 0.0:
            self._stop_price = entry * (1.0 + sl)
            self._entry_price = entry
        return high >= self._stop_price

    def _advance(self, bar: Bar) -> bool:
        close = bar.close.as_double()
        self._stoch.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._macd.update(close)
        self._closes.append(close)
        if (
            len(self._closes) < 3
            or not self._stoch.initialized
            or not self._macd.initialized
        ):
            return False
        c0, c1, c2 = self._closes[-1], self._closes[-2], self._closes[-3]
        v_fast = self._stoch.value_k
        v_slow = self._stoch.value_d
        level = float(self.config.stoch_level)
        if c2 < c1 and c0 > c1 and v_fast < v_slow and v_fast > level:
            self._reversal_pos = 1
        elif c2 > c1 and c0 < c1 and v_fast > v_slow and v_fast < level:
            self._reversal_pos = -1
        return True

    def _combined_signal(self) -> int:
        if self._reversal_pos == 1 and self._macd.pos == 1:
            return 1
        if self._reversal_pos == -1 and self._macd.pos == -1:
            return -1
        return 0

    def _refresh_long_stop(self, high: float) -> None:
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            return
        sl = float(self.config.stop_loss_pct) / 100.0
        trig = float(self.config.trail_trigger_pct) / 100.0
        trail = float(self.config.trail_offset_pct) / 100.0
        original = entry * (1.0 - sl)
        stop_value = entry * (1.0 + trail) if high > entry * (1.0 + trig) else 0.0
        prev = self._stop_price if self._stop_price > 0.0 else 0.0
        self._stop_price = max(stop_value, original, prev)
        self._entry_price = entry

    def _refresh_short_stop(self, low: float) -> None:
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            return
        sl = float(self.config.stop_loss_pct) / 100.0
        trig = float(self.config.trail_trigger_pct) / 100.0
        trail = float(self.config.trail_offset_pct) / 100.0
        original = entry * (1.0 + sl)
        stop_value = entry * (1.0 - trail) if low < entry * (1.0 - trig) else 1.0e12
        prev = self._stop_price if self._stop_price > 0.0 else 1.0e12
        self._stop_price = min(stop_value, original, prev)
        self._entry_price = entry

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        total_qty = sum(float(p.quantity) for p in positions)
        if total_qty == 0.0:
            return None
        weighted = sum(float(p.avg_px_open) * float(p.quantity) for p in positions)
        return weighted / total_qty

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, extreme: float | None = None) -> None:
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
        self._entry_price = price
        sl = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - sl)
        else:
            self._stop_price = price * (1.0 + sl)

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
        self._stoch.reset()
        self._macd.reset()
        self._closes.clear()
        self._reversal_pos = 0
        self._stop_price = self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

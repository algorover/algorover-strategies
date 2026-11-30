from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hma-derivative-trail"


class _PineWma:
    def __init__(self, period: int) -> None:
        self.period = max(1, period)
        self._values: deque[float] = deque(maxlen=self.period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        self.value = sum(v * w for v, w in zip(self._values, weights)) / sum(weights)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _PineHma:
    """``wma(2*wma(src,sm/2)-wma(src,sm), round(sqrt(sm)))``."""

    def __init__(self, length: int) -> None:
        half = max(1, length // 2)
        sqrt_len = max(1, round(math.sqrt(length)))
        self._wma_half = _PineWma(half)
        self._wma_full = _PineWma(length)
        self._wma_outer = _PineWma(sqrt_len)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        wh = self._wma_half.update(src)
        wf = self._wma_full.update(src)
        if wh is None or wf is None:
            return None
        raw = 2.0 * wh - wf
        self.value = self._wma_outer.update(raw)
        return self.value

    def reset(self) -> None:
        self._wma_half.reset()
        self._wma_full.reset()
        self._wma_outer.reset()
        self.value = None


class HmaDerivativeTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    derivative_len: PositiveInt = 1
    hma_length: PositiveInt = 4
    trail_long_pct: PositiveFloat = 25.0
    trail_short_pct: PositiveFloat = 25.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class HmaDerivativeTrail(Strategy):
    """HMA acceleration/jerk/jounce sign entries with ohlc4 percent trail.

    FMZ index 3313. Long when accel, jerk, and jounce are all positive; short when
    all negative. Ratcheting stop at ``ohlc4 * (1 ± trail_pct)`` while positioned.
    Speed (1st derivative) is plotted but not gating entries. 1-hour bars.

    Changelog:
    - 2026-08-14: Initial port; market entries replace Pine percent-of-equity default.
    - 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, trail
      exit latch and restart stop rebuild.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side (seeding its trail stop) only
    once ``on_position_closed`` proves the account flat with no pending orders. The
    existing ratcheting ohlc4 percent trail is kept as the loss exit; a hit cancels
    orders and latches reduce-only closes until actually flat, with no entry on that
    path. After a restart without a recorded stop it is re-seeded from the actual
    average fill before ratcheting.
    """

    def __init__(self, config: HmaDerivativeTrailConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.trail_long_pct < 100.0 or not 0.1 <= config.trail_short_pct < 100.0:
            raise ValueError("trail_long_pct and trail_short_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = _PineHma(int(config.hma_length))
        self._hull_hist: deque[float] = deque(maxlen=5)
        self._speed_hist: deque[float] = deque(maxlen=5)
        self._accel_hist: deque[float] = deque(maxlen=5)
        self._jerk_hist: deque[float] = deque(maxlen=5)
        self._stop_price = 0.0
        self._len = int(config.derivative_len)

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        o = bar.open.as_double()
        h = bar.high.as_double()
        low = bar.low.as_double()
        c = bar.close.as_double()
        ohlc4 = (o + h + low + c) / 4.0
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_price <= 0.0:
            # Restart without a recorded stop: seed it from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._seed_stop(average, long=is_long)
        hit = False
        if in_position and not self._exit_pending:
            hit = self._trail_hit(ohlc4=ohlc4, high=h, low=low, long=is_long)
        if self._exit_pending or hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if long_sig is None or self._has_pending():
            return
        if long_sig and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif short_sig and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, c, ohlc4)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, c, ohlc4)

    def _seed_stop(self, reference: float, *, long: bool) -> None:
        if long:
            self._stop_price = reference * (1.0 - float(self.config.trail_long_pct) / 100.0)
        else:
            self._stop_price = reference * (1.0 + float(self.config.trail_short_pct) / 100.0)

    def _trail_hit(self, *, ohlc4: float, high: float, low: float, long: bool) -> bool:
        """Ratchet the ohlc4 percent stop in the trade's favour, then test it."""
        if long:
            stop_val = ohlc4 * (1.0 - float(self.config.trail_long_pct) / 100.0)
            self._stop_price = max(stop_val, self._stop_price)
            return low <= self._stop_price
        stop_val = ohlc4 * (1.0 + float(self.config.trail_short_pct) / 100.0)
        if self._stop_price <= 0.0:
            self._stop_price = stop_val
        else:
            self._stop_price = min(stop_val, self._stop_price)
        return high >= self._stop_price

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._stop_price = 0.0
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*deferred)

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

    def _average_fill(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool | None, bool | None]:
        o = bar.open.as_double()
        h = bar.high.as_double()
        low = bar.low.as_double()
        c = bar.close.as_double()
        src = (o + h + low + c) / 4.0
        hull = self._hma.update(src)
        if hull is None:
            return None, None
        self._hull_hist.append(hull)
        if len(self._hull_hist) <= self._len:
            return None, None
        speed = (self._hull_hist[-1] - self._hull_hist[-1 - self._len]) / self._len
        self._speed_hist.append(speed)
        if len(self._speed_hist) <= self._len:
            return None, None
        accel = (self._speed_hist[-1] - self._speed_hist[-1 - self._len]) / self._len
        self._accel_hist.append(accel)
        if len(self._accel_hist) <= self._len:
            return None, None
        jerk = (self._accel_hist[-1] - self._accel_hist[-1 - self._len]) / self._len
        self._jerk_hist.append(jerk)
        if len(self._jerk_hist) <= self._len:
            return None, None
        jounce = (self._jerk_hist[-1] - self._jerk_hist[-1 - self._len]) / self._len
        long_sig = accel > 0.0 and jerk > 0.0 and jounce > 0.0
        short_sig = accel < 0.0 and jerk < 0.0 and jounce < 0.0
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, ohlc4: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
            self._seed_stop(ohlc4, long=side == OrderSide.BUY)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma.reset()
        self._hull_hist.clear()
        self._speed_hist.clear()
        self._accel_hist.clear()
        self._jerk_hist.clear()
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

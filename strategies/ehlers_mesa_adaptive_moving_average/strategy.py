from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan, pi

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


STRATEGY_SLUG = "ehlers-mesa-adaptive-moving-average"


class EhlersMesaAdaptiveMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_limit: PositiveFloat = 0.4
    slow_limit: PositiveFloat = 0.04
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MesaAdaptiveState:
    """Incremental Pine-compatible MAMA and FAMA calculation state."""

    def __init__(self, fast_limit: float = 0.4, slow_limit: float = 0.04) -> None:
        if slow_limit > fast_limit:
            raise ValueError("slow_limit must be <= fast_limit")
        self.fast_limit = float(fast_limit)
        self.slow_limit = float(slow_limit)
        self._src: deque[float] = deque(maxlen=4)
        self._sp: deque[float] = deque(maxlen=7)
        self._dt: deque[float] = deque(maxlen=7)
        self._q1: deque[float] = deque(maxlen=7)
        self._i1: deque[float] = deque(maxlen=7)
        self._phase = 0.0
        self._i2 = 0.0
        self._q2 = 0.0
        self._re = 0.0
        self._im = 0.0
        self._p1 = 0.0
        self._p = 0.0
        self._spp = 0.0
        self.mama = 0.0
        self.fama = 0.0

    @staticmethod
    def _lag(values: deque[float], offset: int) -> float:
        return values[-1 - offset] if len(values) > offset else 0.0

    def update(self, source: float) -> tuple[float, float]:
        """Advance one completed bar and return ``(mama, fama)``."""
        self._src.append(float(source))
        sp = (
            4.0 * self._lag(self._src, 0)
            + 3.0 * self._lag(self._src, 1)
            + 2.0 * self._lag(self._src, 2)
            + self._lag(self._src, 3)
        ) / 10.0
        self._sp.append(sp)

        adjustment = 0.075 * self._p + 0.54
        dt = (
            0.0962 * self._lag(self._sp, 0)
            + 0.5769 * self._lag(self._sp, 2)
            - 0.5769 * self._lag(self._sp, 4)
            - 0.0962 * self._lag(self._sp, 6)
        ) * adjustment
        self._dt.append(dt)
        q1 = (
            0.0962 * self._lag(self._dt, 0)
            + 0.5769 * self._lag(self._dt, 2)
            - 0.5769 * self._lag(self._dt, 4)
            - 0.0962 * self._lag(self._dt, 6)
        ) * adjustment
        self._q1.append(q1)
        i1 = self._lag(self._dt, 3)
        self._i1.append(i1)
        ji = (
            0.0962 * self._lag(self._i1, 0)
            + 0.5769 * self._lag(self._i1, 2)
            - 0.5769 * self._lag(self._i1, 4)
            - 0.0962 * self._lag(self._i1, 6)
        ) * adjustment
        jq = (
            0.0962 * self._lag(self._q1, 0)
            + 0.5769 * self._lag(self._q1, 2)
            - 0.5769 * self._lag(self._q1, 4)
            - 0.0962 * self._lag(self._q1, 6)
        ) * adjustment

        previous_i2 = self._i2
        previous_q2 = self._q2
        i2 = 0.2 * (i1 - jq) + 0.8 * previous_i2
        q2 = 0.2 * (q1 + ji) + 0.8 * previous_q2
        re_raw = i2 * previous_i2 + q2 * previous_q2
        im_raw = i2 * previous_q2 - q2 * previous_i2
        self._i2 = i2
        self._q2 = q2
        self._re = 0.2 * re_raw + 0.8 * self._re
        self._im = 0.2 * im_raw + 0.8 * self._im

        p1 = self._p
        if self._im != 0.0 and self._re != 0.0:
            angle = atan(self._im / self._re)
            if angle != 0.0:
                p1 = 2.0 * pi / angle
        previous_p1 = self._p1
        if p1 > 1.5 * previous_p1:
            p2 = 1.5 * previous_p1
        elif p1 < 0.67 * previous_p1:
            p2 = 0.67 * previous_p1
        else:
            p2 = p1
        p3 = min(50.0, max(6.0, p2))
        self._p1 = p1
        self._p = 0.2 * p3 + 0.8 * self._p
        self._spp = 0.33 * self._p + 0.67 * self._spp

        phase = self._phase
        if i1 != 0.0:
            phase = 180.0 / pi * atan(q1 / i1)
        dphase = max(1.0, self._phase - phase)
        self._phase = phase
        alpha = min(self.fast_limit, max(self.slow_limit, self.fast_limit / dphase))
        self.mama = alpha * float(source) + (1.0 - alpha) * self.mama
        self.fama = 0.5 * alpha * self.mama + (1.0 - 0.5 * alpha) * self.fama
        return self.mama, self.fama

    def reset(self) -> None:
        """Restore the exact zero-initialized Pine series state."""
        self.__init__(self.fast_limit, self.slow_limit)


class EhlersMesaAdaptiveMovingAverage(Strategy):
    """Trade MAMA/FAMA direction on completed 30-minute bars.

    FMZ strategy 428090 enters long while MAMA is above FAMA and enters short
    while MAMA is below FAMA. With Pine pyramiding disabled, repeated same-side
    entries are inert and an opposite entry reverses the net position. The
    source has no stop-loss or take-profit behavior.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when
    a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing
    pending; the same-direction state may re-enter on a later bar.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the
    account-balance notional_fraction; close-then-open reversal, stop_loss_pct
    loss exit and exit latch.
    """

    def __init__(self, config: EhlersMesaAdaptiveMovingAverageConfig) -> None:
        super().__init__(config)
        if config.slow_limit > config.fast_limit:
            raise ValueError("slow_limit must be <= fast_limit")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = MesaAdaptiveState(config.fast_limit, config.slow_limit)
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            self._reverse_or_enter(OrderSide.BUY, is_short, close)
        elif short_signal and not is_short:
            self._reverse_or_enter(OrderSide.SELL, is_long, close)

    def _reverse_or_enter(self, side: OrderSide, opposite_open: bool, price: float) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        mama, fama = self._state.update(bar.close.as_double())
        return mama > fama, mama < fama

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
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
        self._state.reset()
        self._exit_pending = False
        self._deferred_entry = None

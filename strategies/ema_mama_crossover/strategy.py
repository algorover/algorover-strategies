from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-mama-crossover"


class EmaMamaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_limit: PositiveFloat = 0.5
    slow_limit: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class MamaState:
    """Incrementally reproduce the recursive MAMA and FAMA equations."""

    def __init__(self, fast_limit: float, slow_limit: float) -> None:
        if slow_limit > fast_limit:
            raise ValueError("slow_limit must be less than or equal to fast_limit")
        self.fast_limit = fast_limit
        self.slow_limit = slow_limit
        self._prices: deque[float] = deque(maxlen=4)
        self._smooth: deque[float] = deque(maxlen=7)
        self._detrender: deque[float] = deque(maxlen=7)
        self._q1: deque[float] = deque(maxlen=7)
        self._i1: deque[float] = deque(maxlen=7)
        self._i2 = 0.0
        self._q2 = 0.0
        self._re = 0.0
        self._im = 0.0
        self._raw_period = 0.0
        self._period = 0.0
        self._smooth_period = 0.0
        self._phase = 0.0
        self.mama = 0.0
        self.fama = 0.0
        self.previous_mama: float | None = None
        self.previous_fama: float | None = None

    @staticmethod
    def _lag(values: deque[float], bars: int) -> float:
        return values[-1 - bars] if len(values) > bars else 0.0

    def update(self, high: float, low: float) -> tuple[float, float] | None:
        source = (high + low) * 0.5
        self._prices.append(source)
        if len(self._prices) < 4:
            return None

        prices = list(self._prices)
        smooth = (4.0 * prices[-1] + 3.0 * prices[-2] + 2.0 * prices[-3] + prices[-4]) / 10.0
        self._smooth.append(smooth)
        adjustment = 0.075 * self._period + 0.54
        detrender = (
            0.0962 * smooth
            + 0.5769 * self._lag(self._smooth, 2)
            - 0.5769 * self._lag(self._smooth, 4)
            - 0.0962 * self._lag(self._smooth, 6)
        ) * adjustment
        self._detrender.append(detrender)
        q1 = (
            0.0962 * detrender
            + 0.5769 * self._lag(self._detrender, 2)
            - 0.5769 * self._lag(self._detrender, 4)
            - 0.0962 * self._lag(self._detrender, 6)
        ) * adjustment
        self._q1.append(q1)
        i1 = self._lag(self._detrender, 3)
        self._i1.append(i1)
        ji = (
            0.0962 * i1
            + 0.5769 * self._lag(self._i1, 2)
            - 0.5769 * self._lag(self._i1, 4)
            - 0.0962 * self._lag(self._i1, 6)
        ) * adjustment
        jq = (
            0.0962 * q1
            + 0.5769 * self._lag(self._q1, 2)
            - 0.5769 * self._lag(self._q1, 4)
            - 0.0962 * self._lag(self._q1, 6)
        ) * adjustment

        previous_i2 = self._i2
        previous_q2 = self._q2
        self._i2 = 0.2 * (i1 - jq) + 0.8 * previous_i2
        self._q2 = 0.2 * (q1 + ji) + 0.8 * previous_q2
        raw_re = self._i2 * previous_i2 + self._q2 * previous_q2
        raw_im = self._i2 * previous_q2 - self._q2 * previous_i2
        self._re = 0.2 * raw_re + 0.8 * self._re
        self._im = 0.2 * raw_im + 0.8 * self._im

        raw_period = self._raw_period
        if self._im != 0.0 and self._re != 0.0:
            angle = math.atan(self._im / self._re)
            if angle != 0.0:
                raw_period = 360.0 / angle
        previous_raw_period = self._raw_period
        if raw_period > 1.5 * previous_raw_period:
            limited_period = 1.5 * previous_raw_period
        elif raw_period < 0.67 * previous_raw_period:
            limited_period = 0.67 * previous_raw_period
        else:
            limited_period = raw_period
        limited_period = min(50.0, max(6.0, limited_period))
        self._raw_period = raw_period
        self._period = 0.2 * limited_period + 0.8 * self._period
        self._smooth_period = 0.33 * self._period + 0.67 * self._smooth_period

        phase = math.atan(q1 / i1) if i1 != 0.0 else 0.0
        delta_phase = max(1.0, self._phase - phase)
        self._phase = phase
        alpha = min(self.fast_limit, max(self.slow_limit, self.fast_limit / delta_phase))
        self.previous_mama = self.mama
        self.previous_fama = self.fama
        self.mama = alpha * source + (1.0 - alpha) * self.mama
        self.fama = 0.5 * alpha * self.mama + (1.0 - 0.5 * alpha) * self.fama
        return self.mama, self.fama

    def crossover_signal(self) -> int:
        """Return 1 for an upward cross, -1 for a downward cross, or 0."""
        if self.previous_mama is None or self.previous_fama is None:
            return 0
        if self.mama > self.fama and self.previous_mama <= self.previous_fama:
            return 1
        if self.mama < self.fama and self.previous_mama >= self.previous_fama:
            return -1
        return 0


class EmaMamaCrossover(Strategy):
    """Trade MAMA and FAMA crossovers from FMZ strategy 430662.

    Despite its title and narrative, the executable Pine source does not calculate
    EMA lines. Its only orders are long and short entries on MAMA/FAMA crossovers.
    Opposite entries reverse the position, and the source defines no stop or target.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite crossover closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source) is
    measured from the actual average entry price (``avg_px_open``) on completed bars, so it
    is rebuilt after a restart; a hit cancels open orders and latches reduce-only closing
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaMamaCrossoverConfig) -> None:
        super().__init__(config)
        if config.slow_limit > config.fast_limit:
            raise ValueError("slow_limit must be less than or equal to fast_limit")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mama = MamaState(float(config.fast_limit), float(config.slow_limit))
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        signal = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal == 0 or self._has_pending():
            return
        if signal > 0 and not is_long:
            side = OrderSide.BUY
        elif signal < 0 and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _update_signal(self, bar: Bar) -> int:
        result = self._mama.update(bar.high.as_double(), bar.low.as_double())
        return self._mama.crossover_signal() if result is not None else 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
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
        self._mama = MamaState(float(self.config.fast_limit), float(self.config.slow_limit))
        self._exit_pending = False
        self._deferred_entry = None

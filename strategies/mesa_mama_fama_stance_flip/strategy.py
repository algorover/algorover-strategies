from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan, pi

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mesa-mama-fama-stance-flip"


class _MesaMamaFama:
    """Pine v4 MESA adaptive MAMA/FAMA from FMZ index 5255."""

    def __init__(self, fast_limit: float, slow_limit: float) -> None:
        self.fast_limit = fast_limit
        self.slow_limit = slow_limit
        self._bar_index = 0
        self._smooth: deque[float] = deque(maxlen=7)
        self._detrender: deque[float] = deque(maxlen=7)
        self._i1: deque[float] = deque(maxlen=7)
        self._q1: deque[float] = deque(maxlen=7)
        self._period = 0.0
        self._smooth_period = 0.0
        self._phase = 0.0
        self._i2_prev = 0.0
        self._q2_prev = 0.0
        self._re_prev = 0.0
        self._im_prev = 0.0
        self._mama = 0.0
        self._fama = 0.0
        self._ready = False

    @staticmethod
    def _nz(value: float) -> float:
        return value

    @staticmethod
    def _lag(values: deque[float], offset: int) -> float:
        if len(values) <= offset:
            return 0.0
        return values[-1 - offset]

    def _hilbert(self, values: deque[float], mult: float) -> float:
        return (
            0.0962 * self._lag(values, 0)
            + 0.5769 * self._lag(values, 2)
            - 0.5769 * self._lag(values, 4)
            - 0.0962 * self._lag(values, 6)
        ) * mult

    def update(self, high: float, low: float) -> tuple[float, float] | None:
        self._bar_index += 1
        price = (high + low) / 2.0
        if self._bar_index <= 5:
            return None

        mult = 0.075 * self._period + 0.54
        smooth = (4.0 * price + 3.0 * self._lag(self._smooth, 0) + 2.0 * self._lag(self._smooth, 1) + self._lag(self._smooth, 2)) / 10.0
        self._smooth.append(smooth)

        detrender = self._hilbert(self._smooth, mult)
        self._detrender.append(detrender)

        q1 = self._hilbert(self._detrender, mult)
        self._q1.append(q1)

        i1 = self._nz(self._lag(self._detrender, 3))
        self._i1.append(i1)

        ji = self._hilbert(self._i1, mult)
        jq = self._hilbert(self._q1, mult)

        i2 = 0.2 * (i1 - jq) + 0.8 * self._i2_prev
        q2 = 0.2 * (q1 + ji) + 0.8 * self._q2_prev

        re_value = 0.2 * (i2 * self._i2_prev + q2 * self._q2_prev) + 0.8 * self._re_prev
        im_value = 0.2 * (i2 * self._q2_prev + q2 * self._i2_prev) + 0.8 * self._im_prev

        period = self._period
        if im_value != 0.0 and re_value != 0.0:
            period = 2.0 * pi / atan(im_value / re_value)

        prev_period = self._period
        if period > 1.5 * prev_period:
            period = 1.5 * prev_period
        if period < 0.67 * prev_period:
            period = 0.67 * prev_period
        if period < 6.0:
            period = 6.0
        if period > 50.0:
            period = 50.0
        period = 0.2 * period + 0.8 * prev_period
        self._period = period

        self._smooth_period = 0.33 * period + 0.67 * self._smooth_period

        phase = (180.0 / pi) * atan(q1 / i1) if i1 != 0.0 else 0.0
        delta_phase = self._phase - phase
        if delta_phase < 1.0:
            delta_phase = 1.0

        alpha = self.fast_limit / delta_phase
        if alpha < self.slow_limit:
            alpha = self.slow_limit

        mama = alpha * price + (1.0 - alpha) * self._mama
        fama = 0.5 * alpha * mama + (1.0 - 0.5 * alpha) * self._fama

        self._i2_prev = i2
        self._q2_prev = q2
        self._re_prev = re_value
        self._im_prev = im_value
        self._phase = phase
        self._mama = mama
        self._fama = fama
        self._ready = True
        return mama, fama

    def reset(self) -> None:
        self._bar_index = 0
        self._smooth.clear()
        self._detrender.clear()
        self._i1.clear()
        self._q1.clear()
        self._period = 0.0
        self._smooth_period = 0.0
        self._phase = 0.0
        self._i2_prev = 0.0
        self._q2_prev = 0.0
        self._re_prev = 0.0
        self._im_prev = 0.0
        self._mama = 0.0
        self._fama = 0.0
        self._ready = False


class MesaMamaFamaStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_limit: PositiveFloat = 0.5
    slow_limit: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: int = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class MesaMamaFamaStanceFlip(Strategy):
    """MESA MAMA/FAMA sticky stance flip.

    FMZ index 5255 (Malas-Adaptive-Moving-Average-Strategy.md). Executable Pine:
    ``strategy.entry("Long")`` when ``FAMA < MAMA``; ``strategy.entry("Short")`` when
    ``FAMA > MAMA``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    2026-08-20: Fix Im homodyne term to ``I2*Q2[1] + Q2*I2[1]`` (Pine plus, not minus).

    Managed runtime contract (2026-09-26, Strategy Refactor V3): every opening is sized
    by the shared capital-fraction decision against the Runtime exposure snapshot. A
    stance flip closes the open position reduce-only first and opens the new side only
    in ``on_position_closed`` once flat with no pending orders. The source has no loss
    exit; the added ``stop_loss_pct`` stop is measured from the actual average entry
    (``avg_px_open``) on completed bars and latches (cancel orders, keep closing
    reduce-only) until actually flat with nothing pending. A position without a
    recoverable average entry is closed through the same latch.
    """

    def __init__(self, config: MesaMamaFamaStanceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mesa = _MesaMamaFama(float(config.fast_limit), float(config.slow_limit))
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry; restart-safe by construction."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a recoverable entry: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        values = self._mesa.update(bar.high.as_double(), bar.low.as_double())
        if values is None:
            return False, False
        mama, fama = values
        long_sig = fama < mama
        short_sig = fama > mama
        if not trade:
            return False, False
        return long_sig, short_sig

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._mesa.reset()
        self._exit_pending = False
        self._deferred_entry = None

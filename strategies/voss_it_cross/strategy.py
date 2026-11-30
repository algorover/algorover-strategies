from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "voss-it-cross"


class _VossFilter:
    def __init__(self, period: int, predict: int, bandwidth: float) -> None:
        self._order = 3 * predict
        pi = 2.0 * math.asin(1.0)
        self._f1 = math.cos(2.0 * pi / period)
        g1 = math.cos(bandwidth * 2.0 * pi / period)
        self._s1 = 1.0 / g1 - math.sqrt(1.0 / (g1 * g1) - 1.0)
        self._s2 = 1.0 + self._s1
        self._s3 = 1.0 - self._s1
        self._x2 = (3.0 + self._order) / 2.0
        self._source_hist: deque[float] = deque(maxlen=3)
        self._filt_hist: deque[float] = deque(maxlen=2)
        self._voss_hist: deque[float] = deque(maxlen=self._order + 1)
        self.voss = 0.0
        self.filt = 0.0
        self.prev_voss = 0.0
        self.prev_filt = 0.0
        self._bar_count = 0

    def update(self, source: float) -> None:
        self.prev_voss = self.voss
        self.prev_filt = self.filt
        self._source_hist.append(source)
        self._bar_count += 1
        if self._bar_count <= self._order or len(self._source_hist) < 3:
            self.filt = 0.0
            self.voss = 0.0
        else:
            x1 = source - self._source_hist[0]
            sum_c = 0.0
            voss_list = list(self._voss_hist)
            for i in range(self._order):
                lag = self._order - i
                past = voss_list[-lag] if len(voss_list) >= lag else 0.0
                sum_c += ((i + 1) / self._order) * past
            prev_filt1 = self._filt_hist[-1] if len(self._filt_hist) >= 1 else 0.0
            prev_filt2 = self._filt_hist[-2] if len(self._filt_hist) >= 2 else 0.0
            filt = 0.5 * self._s3 * x1 + self._f1 * self._s2 * prev_filt1 - self._s1 * prev_filt2
            voss = self._x2 * filt - sum_c
            self.filt = filt
            self.voss = voss
            self._filt_hist.append(filt)
        self._voss_hist.append(self.voss)

    @property
    def initialized(self) -> bool:
        return self._bar_count > self._order

    def reset(self) -> None:
        self._source_hist.clear()
        self._filt_hist.clear()
        self._voss_hist.clear()
        self.voss = self.filt = self.prev_voss = self.prev_filt = 0.0
        self._bar_count = 0


class _InstantaneousTrendline:
    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self._src_hist: deque[float] = deque(maxlen=3)
        self.it = 0.0
        self.lag = 0.0
        self._prev_it1 = 0.0
        self._prev_it2 = 0.0

    def update(self, src: float) -> None:
        self._src_hist.append(src)
        if len(self._src_hist) < 3:
            seed = src
        else:
            s0, s1, s2 = self._src_hist[2], self._src_hist[1], self._src_hist[0]
            seed = (s0 + 2.0 * s1 + s2) / 4.0
        a = self.alpha
        if len(self._src_hist) < 3:
            self.it = seed
        else:
            s0, s1, s2 = self._src_hist[2], self._src_hist[1], self._src_hist[0]
            prev1 = self._prev_it1 if self._prev_it1 != 0.0 else seed
            prev2 = self._prev_it2 if self._prev_it2 != 0.0 else seed
            self.it = (
                (a - (a * a) / 4.0) * s0
                + 0.5 * a * a * s1
                - (a - 0.75 * a * a) * s2
                + 2.0 * (1.0 - a) * prev1
                - (1.0 - a) * (1.0 - a) * prev2
            )
        self.lag = 2.0 * self.it - self._prev_it2 if self._prev_it2 != 0.0 else self.it
        self._prev_it2 = self._prev_it1
        self._prev_it1 = self.it

    @property
    def initialized(self) -> bool:
        return len(self._src_hist) >= 3

    def reset(self) -> None:
        self._src_hist.clear()
        self.it = self.lag = self._prev_it1 = self._prev_it2 = 0.0


class VossItCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    voss_period: PositiveInt = 20
    voss_predict: PositiveInt = 4
    voss_bandwidth: PositiveFloat = 0.25
    it_alpha: PositiveFloat = 0.07
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41
    warmup_days: PositiveInt = 60


class VossItCross(Strategy):
    """Ehlers Voss filter crossed with instantaneous trendline trigger.

    Pine longs when ``lag < it`` and Voss crosses above Filt; shorts when
    ``it > lag`` and Filt crosses above Voss (same IT side filter for both).
    Voss source is ``close``; IT source is ``hl2``. Date-window guards are
    omitted.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    ``stop_loss_pct`` (not in the source) exits from the actual average fill with a latch.

    Changelog:
    - 2026-08-12: Use strict Pine ``crossover`` comparisons (prev strict
      inequality) for Voss/Filt crosses.
    """

    def __init__(self, config: VossItCrossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._voss = _VossFilter(
            int(config.voss_period),
            int(config.voss_predict),
            float(config.voss_bandwidth),
        )
        self._it = _InstantaneousTrendline(float(config.it_alpha))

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        long_sig, short_sig = signals
        price = bar.close.as_double()
        side = None
        if long_sig:
            if not is_long:
                side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        prev_voss = self._voss.voss
        prev_filt = self._voss.filt
        self._voss.update(close)
        self._it.update(hl2)
        if not self._voss.initialized or not self._it.initialized:
            return False, False
        voss_cross_up = prev_voss < prev_filt and self._voss.voss > self._voss.filt
        filt_cross_up = prev_filt < prev_voss and self._voss.filt > self._voss.voss
        long_signal = self._it.lag < self._it.it and voss_cross_up
        short_signal = self._it.it > self._it.lag and filt_cross_up
        return long_signal, short_signal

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._voss.reset()
        self._it.reset()

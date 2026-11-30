from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ranged-volume-dca-long"


def safety_order_fraction(base_fraction: float, multiplier: float, safety_count: int) -> float:
    return base_fraction * math.pow(multiplier, float(safety_count))


def safety_leg_multiplier(safety_multiplier: float, volume_scale: float, safety_count: int) -> float:
    """Safety leg size in units of ``order_fraction`` (the base-entry fraction)."""
    return safety_order_fraction(safety_multiplier, volume_scale, safety_count)


def ladder_multiplier_sum(safety_multiplier: float, volume_scale: float, max_safety_orders: int) -> float:
    """Base entry plus every source-bounded safety leg, in units of ``order_fraction``."""
    return 1.0 + sum(
        safety_leg_multiplier(safety_multiplier, volume_scale, k) for k in range(max_safety_orders)
    )


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


def safety_threshold(
    *,
    initial_price: float,
    price_deviation: float,
    step_scale: float,
    current_so: int,
    max_safe_orders: int,
) -> float:
    if step_scale == 1.0:
        return initial_price - initial_price * price_deviation * step_scale * current_so
    capped = min(current_so, max_safe_orders)
    numer = price_deviation * math.pow(step_scale, capped) - price_deviation
    return initial_price - initial_price * (numer / (step_scale - 1.0))


class RangedVolumeDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    volume_range_length: PositiveInt = 5
    price_deviation_pct: PositiveFloat = 6.0
    take_profit_pct: PositiveFloat = 22.0
    safety_order_multiplier: PositiveFloat = 5.0
    safety_volume_scale: PositiveFloat = 2.0
    safety_step_scale: PositiveFloat = 1.4
    max_safety_orders: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 55.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.002
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.375


class RangedVolumeDcaLong(Strategy):
    """Long-only ranged volume spike entry with DCA safety legs.

    FMZ index 5281 (Ranged-Volume-DCA-Strategy.md). Pine enters long on ranged
    volume ``Up`` (``highest(volume)>highest[1]`` and ``close>open``), pyramids
    with scaled safety orders when price tags the DCA threshold, exits all at
    average-cost take profit. Heikin Ashi source approximated with bar OHLC.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; ``pyramiding=999`` capped
    at ``max_safety_orders`` safety legs after the base entry.
    Review 2026-08-20: base entry only when flat; safety blocked at leg cap /
    orphan flat position.

    Changelog 2026-09-26: Strategy Refactor V3. Every leg is sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot:
    the base entry is ``order_fraction`` (0.002) of initial capital x leverage and
    safety leg ``k`` uses the bounded multiplier
    ``safety_order_multiplier x safety_volume_scale**(k-1)`` (replacing the
    account-balance ``initial_order_fraction`` 0.002 / ``safety_order_fraction``
    0.01). At most the source ``max_safety_orders`` safety legs follow the base
    entry (one per completed bar), and the static invariant
    ``order_fraction x ladder <= max_total_exposure_fraction`` is validated.
    Added ``stop_loss_pct`` loss exit from the actual average fill on completed
    bars; it, or a position without an average entry (e.g. after a restart),
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RangedVolumeDcaLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        ladder = config.order_fraction * ladder_multiplier_sum(
            float(config.safety_order_multiplier),
            float(config.safety_volume_scale),
            int(config.max_safety_orders),
        )
        if ladder > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction x DCA ladder exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._volumes: deque[float] = deque(maxlen=int(config.volume_range_length) + 2)
        self._cycle_active = False
        self._initial_price = 0.0
        self._current_so = 0
        self._safety_legs = 0
        self._avg_price = 0.0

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
            self._update_volume(data, track_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        up_signal = self._update_volume(bar, track_signal=True)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (
            not self.portfolio.is_flat(self.config.instrument_id) and self._stop_required(bar)
        ):
            self._latch_exit()
            return
        if self._cycle_active and not is_long:
            self._reset_cycle_state()
        elif self._cycle_active:
            tp_level = self._avg_price * (1.0 + float(self.config.take_profit_pct) / 100.0)
            if close >= tp_level:
                self._close_cycle()
                return

        if self._has_pending():
            return

        if not self._cycle_active:
            if up_signal and open_ > 0.0 and not is_long and not self.portfolio.is_net_short(
                self.config.instrument_id
            ):
                self._start_cycle(close)
            return

        if not is_long:
            self._reset_cycle_state()
            return

        max_safety = int(self.config.max_safety_orders)
        if self._safety_legs >= max_safety or self._current_so > max_safety:
            return

        threshold = safety_threshold(
            initial_price=self._initial_price,
            price_deviation=float(self.config.price_deviation_pct) / 100.0,
            step_scale=float(self.config.safety_step_scale),
            current_so=self._current_so,
            max_safe_orders=int(self.config.max_safety_orders),
        )
        if close <= threshold:
            multiplier = safety_leg_multiplier(
                float(self.config.safety_order_multiplier),
                float(self.config.safety_volume_scale),
                self._current_so - 1,
            )
            fill_price = close
            old_qty = self._position_qty()
            added = self._buy(multiplier, fill_price)
            added_qty = 0.0 if added is None else float(added)
            if added_qty > 0.0:
                total_qty = old_qty + added_qty
                self._avg_price = (
                    (self._avg_price * old_qty) + (fill_price * added_qty)
                ) / total_qty
                self._current_so += 1
                self._safety_legs += 1

    def _update_volume(self, bar: Bar, *, track_signal: bool) -> bool:
        volume = bar.volume.as_double()
        self._volumes.append(volume)
        length = int(self.config.volume_range_length)
        if len(self._volumes) < length + 1:
            return False
        window = list(self._volumes)[-length:]
        prev_window = list(self._volumes)[-(length + 1) : -1]
        highest = max(window)
        prev_highest = max(prev_window)
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        up = highest > prev_highest and close > open_
        return up if track_signal else False

    def _start_cycle(self, close: float) -> None:
        if self._buy(1.0, close) is None:
            return
        self._cycle_active = True
        self._initial_price = close
        self._current_so = 1
        self._safety_legs = 0
        self._avg_price = close

    def _close_cycle(self) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_cycle_state()

    def _reset_cycle_state(self) -> None:
        self._cycle_active = False
        self._initial_price = 0.0
        self._current_so = 0
        self._safety_legs = 0
        self._avg_price = 0.0

    def _buy(self, size_multiplier: float, price: float):
        """Size one exposure-increasing leg; return the submitted quantity or None."""
        quantity = self._qty(price, size_multiplier)
        if quantity is None:
            return None
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return quantity

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Use the Runtime snapshot; filled legs count as gross, open legs as reserved."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "strategy_size_multiplier": size_multiplier,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._reset_cycle_state()
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _position_qty(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return positions[0].quantity.as_double()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._volumes.clear()
        self._reset_cycle_state()

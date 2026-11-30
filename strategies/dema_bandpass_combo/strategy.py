from __future__ import annotations

import math
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

def reversal_position(
    *,
    high: float,
    low: float,
    previous_high: float,
    previous_low: float,
    ema: float,
    previous_close: float,
    previous_position: int,
) -> int:
    """Return -1, 0, or 1 using the PineScript nHH, nLL, and nXS rules."""
    if previous_position not in {-1, 0, 1}:
        raise ValueError("previous_position must be -1, 0, or 1")
    highest = max(high, previous_high)
    lowest = min(low, previous_low)
    reversal = lowest if lowest > ema or highest < ema else highest
    if reversal > previous_close:
        return -1
    if reversal < previous_close:
        return 1
    return previous_position


class BandpassTracker:
    """Pine BPF sticky stance with sell/buy zones."""

    def __init__(self, *, length: int, delta: float, sell_zone: float, buy_zone: float) -> None:
        self.length = length
        self.delta = delta
        self.sell_zone = sell_zone
        self.buy_zone = buy_zone
        beta = math.cos(math.pi * (360.0 / length) / 180.0)
        gamma = 1.0 / math.cos(math.pi * (720.0 * delta / length) / 180.0)
        self.alpha = gamma - math.sqrt(gamma * gamma - 1.0)
        self.beta = beta
        self._bp_prev1 = 0.0
        self._bp_prev2 = 0.0
        self._hl2_prev1 = 0.0
        self._hl2_prev2 = 0.0
        self._pos = 0

    def update(self, *, high: float, low: float) -> int:
        hl2 = (high + low) / 2.0
        bp = (
            0.5 * (1.0 - self.alpha) * (hl2 - self._hl2_prev2)
            + self.beta * (1.0 + self.alpha) * self._bp_prev1
            - self.alpha * self._bp_prev2
        )
        if bp > self.sell_zone:
            self._pos = 1
        elif bp <= self.buy_zone:
            self._pos = -1
        self._bp_prev2 = self._bp_prev1
        self._bp_prev1 = bp
        self._hl2_prev2 = self._hl2_prev1
        self._hl2_prev1 = hl2
        return self._pos

    def reset(self) -> None:
        self._bp_prev1 = 0.0
        self._bp_prev2 = 0.0
        self._hl2_prev1 = 0.0
        self._hl2_prev2 = 0.0
        self._pos = 0


class DemaBandpassComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    bpf_length: PositiveInt = 20
    bpf_delta: float = 0.5
    bpf_sell_zone: float = 5.0
    bpf_buy_zone: float = -5.0
    trade_reverse: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 60


class DemaBandpassCombo(Strategy):
    """Combo 2/20 EMA reversal plus bandpass filter agreement.

    FMZ index 3125 (Combination-Trading-Strategy-Based-on-Dual-EMA-and-Bandpass-Filter.md).
    Executable Pine combines ``EMA20(Length)`` and ``BPF``; both must agree for directional
    ``pos``, otherwise flat with ``strategy.close_all``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-13: BPF ``hl2 - hl2[2]`` lag was one bar; now two-bar lag aligned with Pine.
    """

    def __init__(self, config: DemaBandpassComboConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._bpf = BandpassTracker(
            length=int(config.bpf_length),
            delta=float(config.bpf_delta),
            sell_zone=float(config.bpf_sell_zone),
            buy_zone=float(config.bpf_buy_zone),
        )
        self._previous_bar: Bar | None = None
        self._ema_pos = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            self.clock.utc_now() - timedelta(days=self.config.warmup_days),
            None,
            0,
            None,
            None,
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(bar=data, trade=False)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        possig = self._advance(bar=bar, trade=True)
        if self._holding_limit_reached():
            return
        if possig is None or self._has_pending():
            return
        self._apply_signal(possig, bar.close.as_double())

    def _advance(self, *, bar: Bar, trade: bool) -> int | None:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        bpf_pos = self._bpf.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        )
        if self._previous_bar is None or not self._ema.initialized:
            self._previous_bar = bar
            return None
        self._ema_pos = reversal_position(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            previous_high=self._previous_bar.high.as_double(),
            previous_low=self._previous_bar.low.as_double(),
            ema=float(self._ema.value),
            previous_close=self._previous_bar.close.as_double(),
            previous_position=self._ema_pos,
        )
        self._previous_bar = bar
        if not trade:
            return None
        if self._ema_pos == 1 and bpf_pos == 1:
            pos = 1
        elif self._ema_pos == -1 and bpf_pos == -1:
            pos = -1
        else:
            pos = 0
        if self.config.trade_reverse:
            if pos == 1:
                return -1
            if pos == -1:
                return 1
        return pos

    def _apply_signal(self, possig: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if possig == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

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
                strategy_slug="dema-bandpass-combo", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-bandpass-combo", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._ema.reset()
        self._bpf.reset()
        self._previous_bar = None
        self._ema_pos = 0

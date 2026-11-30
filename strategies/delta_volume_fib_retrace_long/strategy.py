from __future__ import annotations

from collections import deque
from datetime import timedelta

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


class DeltaVolumeFibRetraceLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    delta_period: PositiveInt = 14
    fib_lookback: PositiveInt = 21
    fib_exit_ratio: PositiveFloat = 0.5
    fib_entry_ratio: PositiveFloat = 0.786
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 45


class DeltaVolumeFibRetraceLong(Strategy):
    """Delta volume plus Fibonacci swing levels, long-only.

    FMZ index 3446 (Delta-Volume-with-Fibonacci-Levels-Trading-Strategy.md). Buyer
    volume when ``close > open``, seller when ``close < open``; delta is rolling
    sum difference over ``N``. Long while ``delta > 0`` and price above fib entry
    band; close when ``delta < 0`` and price below fib exit band. Executable Pine
    uses ``0.5`` / ``0.786`` for the plotted 38.2% / 61.8% labels (not 0.382 /
    0.618). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-14: initial port; sticky re-entry while conditions hold.
    """

    def __init__(self, config: DeltaVolumeFibRetraceLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._buy_volumes: deque[float] = deque(maxlen=int(config.delta_period))
        self._sell_volumes: deque[float] = deque(maxlen=int(config.delta_period))
        fib_len = int(config.fib_lookback)
        self._highs: deque[float] = deque(maxlen=fib_len)
        self._lows: deque[float] = deque(maxlen=fib_len)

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
        if self._holding_limit_reached():
            return
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        delta, fib_exit, fib_entry, close = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        long_cond = delta > 0.0 and close > fib_entry
        exit_cond = delta < 0.0 and close < fib_exit
        if long_cond and not is_long:
            self._enter(OrderSide.BUY, close)
        elif exit_cond and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool):
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        buy_vol = volume if close > open_px else 0.0
        sell_vol = volume if close < open_px else 0.0
        self._buy_volumes.append(buy_vol)
        self._sell_volumes.append(sell_vol)
        self._highs.append(high)
        self._lows.append(low)
        delta_period = int(self.config.delta_period)
        fib_len = int(self.config.fib_lookback)
        if len(self._buy_volumes) < delta_period or len(self._highs) < fib_len:
            return None
        delta = sum(self._buy_volumes) - sum(self._sell_volumes)
        highest = max(self._highs)
        lowest = min(self._lows)
        span = highest - lowest
        fib_exit = lowest + span * float(self.config.fib_exit_ratio)
        fib_entry = lowest + span * float(self.config.fib_entry_ratio)
        if not trade:
            return None
        return delta, fib_exit, fib_entry, close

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
                strategy_slug="delta-volume-fib-retrace-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="delta-volume-fib-retrace-long", instrument_id=str(self.config.instrument_id),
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
        self._buy_volumes.clear()
        self._sell_volumes.clear()
        self._highs.clear()
        self._lows.clear()

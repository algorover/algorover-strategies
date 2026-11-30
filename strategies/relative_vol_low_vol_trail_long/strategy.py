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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "relative-vol-low-vol-trail-long"


class RelativeVolLowVolTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    boll_length: PositiveInt = 20
    atr_length: PositiveInt = 10
    atr_mult: PositiveFloat = 2.0
    volume_sma_length: PositiveInt = 5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class RelativeVolLowVolTrailLong(Strategy):
    """Relative volume + low volatility long with ATR trail and engulfing exit.

    FMZ index 3524 (Relative-Volume-Trend-Following-Trading-Strategy.md). Executable Pine:
    long when ``close > open and volume > sma(volume,5) and ATR*2 > 2*stdev(close,20)``;
    trail stop on ``low <= stop_loss`` where stop ratchets ``max(prev, low - ATR*2)``;
    exit on bearish engulfing when volatility expands. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. One position replaces Pine pyramiding adds.
    Changelog 2026-08-14: initial port; exits before pending gate.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). One long position, no adds. The ATR trail
    stop and engulfing exit cancel open orders and close reduce-only through a latch
    that holds (no entries) until actually flat with nothing pending. After a restart an
    open long without trail state rebuilds its stop from the actual average entry
    (``avg_px_open - ATR*mult``); a net long without a strategy position is closed.
    """

    def __init__(self, config: RelativeVolLowVolTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.boll_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_bar: tuple[float, float, float, float] | None = None
        self._stop_price = 0.0
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        exit_hit = False
        if is_long:
            atr_x2 = signals["atr_x2"]
            if self._stop_price <= 0.0:
                # Restart without trail state: rebuild from the actual average entry.
                entry = self._average_entry()
                if entry is None:
                    exit_hit = True
                else:
                    self._stop_price = entry - atr_x2
            if exit_hit or low <= self._stop_price or signals["engulfing_exit"]:
                exit_hit = True
            else:
                candidate = low - atr_x2
                self._stop_price = max(self._stop_price, candidate)

        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending():
            return

        if signals["entry_long"] and not is_long:
            if self._enter(OrderSide.BUY, close):
                self._stop_price = low - signals["atr_x2"]

    def _advance(self, bar: Bar, *, trade: bool):
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._atr.update_raw(high, low, close)
        self._closes.append(close)
        self._volumes.append(volume)

        boll_len = int(self.config.boll_length)
        vol_len = int(self.config.volume_sma_length)
        if len(self._closes) < boll_len or len(self._volumes) < vol_len or not self._atr.initialized:
            self._prev_bar = (open_, high, low, close)
            return None

        closes = list(self._closes)
        mean = sum(closes) / boll_len
        stdev = math.sqrt(sum((value - mean) ** 2 for value in closes) / boll_len)
        boll_sdev_x2 = 2.0 * stdev
        atr_x2 = float(self._atr.value) * float(self.config.atr_mult)
        is_low_volat = atr_x2 > boll_sdev_x2
        relative_vol = sum(self._volumes) / vol_len

        engulfing_exit = False
        prev = self._prev_bar
        if prev is not None:
            prev_open, prev_high, prev_low, prev_close = prev
            body = abs(close - open_)
            prev_body = abs(prev_close - prev_open)
            engulfing = low < prev_low and high > prev_high and body > prev_body
            bar_range = high - low
            engulfing_exit = (
                close < open_
                and not is_low_volat
                and engulfing
                and bar_range > atr_x2
            )

        entry_long = close > open_ and volume > relative_vol and is_low_volat
        self._prev_bar = (open_, high, low, close)
        if not trade:
            return None
        return {
            "entry_long": entry_long,
            "engulfing_exit": engulfing_exit,
            "atr_x2": atr_x2,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._stop_price = 0.0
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._volumes.clear()
        self._atr.reset()
        self._prev_bar = None
        self._stop_price = 0.0

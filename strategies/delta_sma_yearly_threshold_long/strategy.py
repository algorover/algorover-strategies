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

from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DeltaSmaYearlyThresholdLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    delta_sma_length: PositiveInt = 14
    lookback_bars: PositiveInt = 365
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.34
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 90


class DeltaSmaYearlyThresholdLong(Strategy):
    """Long-only delta-SMA yearly high/low threshold entries.

    FMZ index 3112 — 基于历史Delta-SMA高低点的交易趋势捕捉策略-Delta-SMA-Historical-High-Low-Based-Trend-Capture-Strategy.md.
    ``delta = buy_volume - sell_volume`` from bar direction; SMA(14) vs 365-bar
    high/low thresholds. Buy after very-low state and cross above 0; close after
    cross above 90% high then drop below 50% high. Bar TF: source ``period: 2h``
    → ``2-HOUR-LAST-EXTERNAL``.
    Lookback is 365 bars per executable Pine (not calendar days on 2h).
    2026-08-13: reset ``was_very_low`` via ``crossover(10000)`` like Pine (comment
    says 0 but code uses 10000); evaluate buy before that reset would fire.
    """

    def __init__(self, config: DeltaSmaYearlyThresholdLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._delta_sma = SimpleMovingAverage(int(config.delta_sma_length))
        lookback = int(config.lookback_bars)
        self._sma_history: deque[float] = deque(maxlen=lookback)
        self._was_very_low = False
        self._crossed_above_70 = False
        self._prev_delta_sma: float | None = None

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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._holding_limit_reached():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()
        buy_vol = volume if close > open_ else 0.0
        sell_vol = volume if close < open_ else 0.0
        delta = buy_vol - sell_vol

        prev_sma = self._prev_delta_sma
        self._delta_sma.update_raw(delta)
        buy_sig = sell_sig = False

        if not self._delta_sma.initialized:
            return buy_sig, sell_sig

        delta_sma = float(self._delta_sma.value)
        self._sma_history.append(delta_sma)

        if len(self._sma_history) < 2:
            self._prev_delta_sma = delta_sma
            return buy_sig, sell_sig

        low_1yr = min(self._sma_history)
        high_1yr = max(self._sma_history)
        very_low_threshold = low_1yr * 0.7
        above_70_threshold = high_1yr * 0.9
        below_60_threshold = high_1yr * 0.5

        if delta_sma < very_low_threshold:
            self._was_very_low = True

        crossed_up = prev_sma is not None and prev_sma <= 0.0 < delta_sma
        if trade:
            buy_sig = self._was_very_low and crossed_up
            sell_sig = self._crossed_above_70 and delta_sma < below_60_threshold

        # Pine uses crossover(10000) with a comment "crossing 0" — threshold never
        # hits for normal delta_sma, so was_very_low persists until the next dip.
        if prev_sma is not None and prev_sma <= 10000.0 < delta_sma:
            self._was_very_low = False

        if prev_sma is not None and prev_sma <= above_70_threshold < delta_sma:
            self._crossed_above_70 = True
        if delta_sma < below_60_threshold * 0.5 and self._crossed_above_70:
            self._crossed_above_70 = False

        self._prev_delta_sma = delta_sma
        return buy_sig, sell_sig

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
                strategy_slug="delta-sma-yearly-threshold-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="delta-sma-yearly-threshold-long", instrument_id=str(self.config.instrument_id),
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
        self._delta_sma.reset()
        self._sma_history.clear()
        self._was_very_low = False
        self._crossed_above_70 = False
        self._prev_delta_sma = None

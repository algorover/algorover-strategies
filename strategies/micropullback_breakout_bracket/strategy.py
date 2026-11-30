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
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "micropullback-breakout-bracket"


class MicropullbackBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vol_lookback: PositiveInt = 20
    vol_multiplier: PositiveFloat = 1.5
    large_candle_atr_frac: PositiveFloat = 0.5
    max_red_pullback: PositiveInt = 3
    max_retracement_pct: PositiveFloat = 50.0
    reward_risk_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MicropullbackBreakoutBracket(Strategy):
    """Large green candle micropullback breakout with 2R bracket.

    FMZ index 3668 (Quantitative-Momentum-Based-Micropullback-Breakout-Strategy.md).
    State machine: large green candle with volume/ATR filters → pullback → entry when
    price breaks prior high after red pullback; bracket stop at pullback low and 2R TP.
    Pine absolute ``volume > 200000`` omitted (B-class); volume multiplier only.
    Limit entry at ``high[1]`` approximated when ``high >= high[1]``. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: initial port; state-2 red path always increments
    consecutive-red count like Pine (not only when volume filter passes).

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (one long position), and no entry is submitted
    while an order is pending. After a restart an open position without recorded
    bracket state is closed through a persistent exit latch (cancel open orders, keep
    closing reduce-only until flat with nothing pending; no entry meanwhile), because
    the pullback-low stop cannot be rebuilt from the average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, pending-order entry
    guard and restart exit latch.
    """

    def __init__(self, config: MicropullbackBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(14)
        self._avg_volume = SimpleMovingAverage(int(config.vol_lookback))
        self._prev_bar: Bar | None = None
        self._state = 0
        self._wave_start_price: float | None = None
        self._wave_highest_price: float | None = None
        self._largest_green_vol: float | None = None
        self._consecutive_red_pulls = 0
        self._wave_pullback_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            # Restart without bracket state: the pullback-low stop cannot be rebuilt.
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        elif is_long:
            if self._stop_price > 0.0 and low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
            elif self._take_profit_price > 0.0 and high >= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = False

        if signals["trigger"] and not is_long and not self._has_pending():
            entry_price = signals["entry_ref_high"]
            if entry_price is not None and high >= entry_price and self._wave_pullback_low is not None:
                stop_price = self._wave_pullback_low
                risk = entry_price - stop_price
                if risk > 0.0:
                    self._enter(entry_price, stop_price, entry_price + risk * float(self.config.reward_risk_ratio))

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._atr.update_raw(high, low, close)
        self._avg_volume.update_raw(volume)
        if not self._atr.initialized or not self._avg_volume.initialized:
            self._prev_bar = bar
            return None

        atr = float(self._atr.value)
        avg_vol = float(self._avg_volume.value)
        is_green = close >= open_px
        is_red = close < open_px
        is_large_green = (
            is_green
            and (close - open_px) > atr * float(self.config.large_candle_atr_frac)
            and volume > avg_vol * float(self.config.vol_multiplier)
        )

        trigger = False
        entry_ref_high: float | None = None
        prev_high = self._prev_bar.high.as_double() if self._prev_bar is not None else None
        if self._state == 0:
            self._wave_pullback_low = None
            if is_large_green:
                self._state = 1
                self._wave_start_price = open_px
                self._wave_highest_price = high
                self._largest_green_vol = volume
                self._consecutive_red_pulls = 0
        elif self._state == 1:
            if is_green:
                self._wave_highest_price = max(self._wave_highest_price or high, high)
                if volume > (self._largest_green_vol or 0.0):
                    self._largest_green_vol = volume
            else:
                self._state = 2
                self._consecutive_red_pulls = 1
                self._wave_pullback_low = low
        elif self._state == 2:
            if is_red:
                if volume > (self._largest_green_vol or 0.0):
                    self._state = 0
                self._consecutive_red_pulls += 1
                if self._consecutive_red_pulls >= int(self.config.max_red_pullback) + 1:
                    self._state = 0
                if self._wave_start_price is not None and self._wave_highest_price is not None:
                    retracement = self._wave_start_price + (
                        float(self.config.max_retracement_pct) / 100.0
                    ) * (self._wave_highest_price - self._wave_start_price)
                    self._wave_pullback_low = min(self._wave_pullback_low or low, low)
                    if close < retracement:
                        self._state = 0
            else:
                self._consecutive_red_pulls = 0
                if prev_high is not None and high > prev_high:
                    trigger = True
                    entry_ref_high = prev_high
                    self._state = 3
        elif self._state == 3:
            self._state = 0

        self._prev_bar = bar
        if not trade:
            return None
        return {"trigger": trigger, "entry_ref_high": entry_ref_high}

    def _enter(self, entry_price: float, stop_price: float, take_profit: float) -> None:
        quantity = self._qty(entry_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._stop_price = stop_price
        self._take_profit_price = take_profit

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._atr.reset()
        self._avg_volume.reset()
        self._prev_bar = None
        self._state = 0
        self._wave_start_price = None
        self._wave_highest_price = None
        self._largest_green_vol = None
        self._consecutive_red_pulls = 0
        self._wave_pullback_low = None
        self._clear_brackets()
        self._exit_pending = False

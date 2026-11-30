from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-bounce-swing-bracket-flip"


class EmaBounceSwingBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    swing_loopback: PositiveInt = 10
    swing_sl_pct: PositiveFloat = 0.2
    take_profit_rr: PositiveFloat = 1.2
    use_swing_bracket: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaBounceSwingBracketFlip(Strategy):
    """EMA bounce entries with swing low/high bracket exits.

    FMZ index 5057 (Exponential-Moving-Average-Bounce-Strategy.md). Long when
    prior bar low was above EMA, current low pierces below, and close reclaims
    above EMA; short mirror on high pierce from below. Swing stop/TP uses
    ``lowest/highest(loopback)`` with ``0.2%`` cushion and RR 1.2. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine default ``DPR=false`` — entries
    only when flat, no direct position reverse.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot; entries only when flat with nothing
    pending. A bracket hit cancels open orders and closes reduce-only, latching
    until flat with nothing pending (no entry on that bar). The swing bracket is
    the only loss exit, so ``use_swing_bracket`` must stay true. A position found
    without recorded brackets (restart/external) cannot rebuild the swing stop
    from ``avg_px_open`` and is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    unknown-bracket close.
    Changelog 2026-08-20: skip entries while already long/short (was incorrectly
    closing the opposite side on every bounce signal).
    """

    def __init__(self, config: EmaBounceSwingBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not config.use_swing_bracket:
            raise ValueError("use_swing_bracket must be true: the swing bracket is the loss exit")
        if not 0.01 <= config.swing_sl_pct < 100:
            raise ValueError("swing_sl_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        loop = int(config.swing_loopback)
        self._lows: deque[float] = deque(maxlen=loop)
        self._highs: deque[float] = deque(maxlen=loop)
        self._prev_low_above = False
        self._prev_high_below = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_ll = 0.0
        self._entry_hh = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Unknown brackets (restart/external) count as a hit: close, never hold unprotected.
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if bracket_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending() or in_position:
            return

        if signals["long"]:
            if self._enter(OrderSide.BUY, close):
                self._set_long_brackets(close)
        elif signals["short"]:
            if self._enter(OrderSide.SELL, close):
                self._set_short_brackets(close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _swing_levels(self) -> tuple[float, float] | None:
        loop = int(self.config.swing_loopback)
        if len(self._lows) < loop or len(self._highs) < loop:
            return None
        cushion = float(self.config.swing_sl_pct) / 100.0
        ll = min(self._lows) * (1.0 - cushion)
        hh = max(self._highs) * (1.0 + cushion)
        return ll, hh

    def _set_long_brackets(self, entry: float) -> None:
        levels = self._swing_levels()
        if levels is None:
            return
        ll, _ = levels
        self._entry_ll = ll
        self._stop_price = ll
        rr = float(self.config.take_profit_rr)
        self._take_profit_price = entry + (entry - ll) * rr

    def _set_short_brackets(self, entry: float) -> None:
        levels = self._swing_levels()
        if levels is None:
            return
        _, hh = levels
        self._entry_hh = hh
        self._stop_price = hh
        rr = float(self.config.take_profit_rr)
        self._take_profit_price = entry - (hh - entry) * rr

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._lows.append(low)
        self._highs.append(high)
        self._ema.update_raw(close)
        if not self._ema.initialized:
            return None
        ema = float(self._ema.value)
        low_above = low > ema
        low_below = low < ema
        high_above = high > ema
        high_below = high < ema
        bull = self._prev_low_above and low_below and close > ema
        bear = self._prev_high_below and high_above and close < ema
        self._prev_low_above = low_above
        self._prev_high_below = high_below
        if not trade:
            return None
        return {"long": bull, "short": bear}

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_ll = 0.0
        self._entry_hh = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self._clear_brackets()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._ema.reset()
        self._lows.clear()
        self._highs.clear()
        self._prev_low_above = False
        self._prev_high_below = False
        self._clear_brackets()
        self._exit_pending = False

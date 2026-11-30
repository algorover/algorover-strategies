from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbSrDistanceBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    swing_length: PositiveInt = 5
    support_distance_pct: PositiveFloat = 0.25
    stop_loss_pct: PositiveFloat = 0.15
    take_profit_ratio: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class BbSrDistanceBracket(Strategy):
    """Bollinger breakout past dynamic support/resistance with 1:R brackets.

    FMZ index 3870 (Multi-Layer-Bollinger-Bands-Support-Resistance-Price-Breakout-...md).
    Long when ``close < lower BB`` and ``close <= validSupport - distance``; short when
    ``close > upper BB`` and ``close >= validResistance + distance`` with zero position.
    Pine pip distances (25/15) converted to ``support_distance_pct`` / ``stop_loss_pct``.
    Take-profit is ``take_profit_ratio`` times stop distance. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``. Review 2026-08-17: long/short entries no longer require
    both valid support and resistance (Pine gates each side independently).
    """

    def __init__(self, config: BbSrDistanceBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        sl = int(config.swing_length)
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._lows: deque[float] = deque(maxlen=sl + 2)
        self._highs: deque[float] = deque(maxlen=sl + 2)
        self._support_level = 0.0
        self._resistance_level = 0.0
        self._valid_support = 0.0
        self._valid_resistance = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_brackets_from_position(long=is_long)
        if (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
            is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        if is_long or is_short:
            return

        long_sig, short_sig = signals
        dist = close * float(self.config.support_distance_pct) / 100.0
        stop_dist = close * float(self.config.stop_loss_pct) / 100.0
        rr = float(self.config.take_profit_ratio)

        if long_sig and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
            self._stop_price = low - stop_dist
            self._take_profit_price = close + stop_dist * rr
        elif short_sig and self.config.allow_short:
            self._enter(OrderSide.SELL, close)
            self._stop_price = high + stop_dist
            self._take_profit_price = close - stop_dist * rr

    def _bb(self, close: float) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.bb_mult) * (var ** 0.5)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        sl = int(self.config.swing_length)

        self._closes.append(close)
        self._lows.append(low)
        self._highs.append(high)

        if len(self._lows) >= sl + 2:
            lows_window = list(self._lows)[-(sl + 1) : -1]
            prev_low = self._lows[-2]
            if lows_window and min(lows_window) == prev_low:
                self._support_level = prev_low
            highs_window = list(self._highs)[-(sl + 1) : -1]
            prev_high = self._highs[-2]
            if highs_window and max(highs_window) == prev_high:
                self._resistance_level = prev_high

        if self._support_level > 0.0:
            tol = self._support_level * 0.0005
            if self._support_level - tol <= low <= self._support_level + tol:
                self._valid_support = self._support_level
        if self._resistance_level > 0.0:
            tol = self._resistance_level * 0.0005
            if self._resistance_level - tol <= high <= self._resistance_level + tol:
                self._valid_resistance = self._resistance_level

        bands = self._bb(close)
        long_sig = short_sig = False
        if trade and bands is not None:
            _, upper, lower = bands
            dist = close * float(self.config.support_distance_pct) / 100.0
            if self._valid_support > 0.0:
                long_sig = close < lower and close <= self._valid_support - dist
            if self._valid_resistance > 0.0:
                short_sig = close > upper and close >= self._valid_resistance + dist

        if bands is None:
            return None
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            return (self._stop_price > 0.0 and low <= self._stop_price) or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        return (self._stop_price > 0.0 and high >= self._stop_price) or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _refresh_brackets_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        target_fraction = stop_fraction * float(self.config.take_profit_ratio)
        if long:
            self._stop_price = entry * (1.0 - stop_fraction)
            self._take_profit_price = entry * (1.0 + target_fraction)
        else:
            self._stop_price = entry * (1.0 + stop_fraction)
            self._take_profit_price = entry * (1.0 - target_fraction)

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-sr-distance-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-sr-distance-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lows.clear()
        self._highs.clear()
        self._support_level = 0.0
        self._resistance_level = 0.0
        self._valid_support = 0.0
        self._valid_resistance = 0.0
        self._clear_brackets()

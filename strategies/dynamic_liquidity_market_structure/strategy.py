from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-liquidity-market-structure"


class DynamicLiquidityMarketStructureConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mode: str = "Both"
    enable_take_profit: bool = True
    stop_loss_pips: PositiveInt = 10
    take_profit_pips: PositiveInt = 20
    upper_liquidity_lookback: PositiveInt = 10
    lower_liquidity_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicLiquidityMarketStructure(Strategy):
    """Trade internal structure shifts after a rolling liquidity touch.

    The implementation preserves the daily Pine strategy's close-based entries,
    opposing-signal exits, tick-sized stop and take-profit distances, and its
    three-bar signal lock. Historical bars seed state without producing trades.

    Managed runtime: one position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. The tick stop is measured from the
    actual average fill once a position exists and latches a reduce-only exit
    until flat with no pending orders.
    """

    _MODES = {"Both", "Bullish Only", "Bearish Only"}

    def __init__(self, config: DynamicLiquidityMarketStructureConfig) -> None:
        super().__init__(config)
        if config.mode not in self._MODES:
            raise ValueError("mode must be Both, Bullish Only, or Bearish Only")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.upper_liquidity_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.lower_liquidity_lookback))
        self._bullish_count = 0
        self._bearish_count = 0
        self._lowest_bullish_price: float | None = None
        self._highest_bearish_price: float | None = None
        self._previous_bullish_price: float | None = None
        self._previous_bearish_price: float | None = None
        self._touched_lower_liquidity = False
        self._touched_upper_liquidity = False
        self._locked_bullish = False
        self._locked_bearish = False
        self._bars_since_liquidity_signal: int | None = None
        self._entry_price: float | None = None
        self._position_side: str | None = None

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
            self._advance_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance_bar(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            self._position_side = "long"
        elif is_short:
            self._position_side = "short"
        if is_long or is_short:
            average = self._average_entry()
            if average is not None:
                self._entry_price = average
        if self._exit_pending or self._stop_breached(close, is_long=is_long, is_short=is_short):
            self._latch_risk_exit(is_long or is_short)
            return

        if self._should_exit(signals, close, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None
            self._position_side = None
            return

        if is_long or is_short or self._has_pending():
            return
        if signals["bearish"] and self.config.mode in {"Both", "Bearish Only"}:
            self._enter(OrderSide.SELL, close, "short")
        elif signals["bullish"] and self.config.mode in {"Both", "Bullish Only"}:
            self._enter(OrderSide.BUY, close, "long")

    def _advance_bar(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        return self._advance_prices(
            open_px=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            trade=trade,
        )

    def _advance_prices(
        self,
        *,
        open_px: float,
        high: float,
        low: float,
        close: float,
        trade: bool,
    ) -> dict[str, bool] | None:
        """Advance the Pine state machine and return same-bar signal flags."""
        if close > open_px:
            self._bullish_count += 1
            self._bearish_count = 0
            if self._bullish_count == 1 or self._lowest_bullish_price is None:
                self._lowest_bullish_price = low
            else:
                self._lowest_bullish_price = min(self._lowest_bullish_price, low)
        elif close < open_px:
            self._bearish_count += 1
            self._bullish_count = 0
            if self._bearish_count == 1 or self._highest_bearish_price is None:
                self._highest_bearish_price = high
            else:
                self._highest_bearish_price = max(self._highest_bearish_price, high)
        else:
            self._bullish_count = 0
            self._bearish_count = 0
            self._lowest_bullish_price = None
            self._highest_bearish_price = None

        bearish_shift = (
            self._previous_bullish_price is not None
            and self._lowest_bullish_price is not None
            and close < self._previous_bullish_price
            and close < self._lowest_bullish_price
        )
        bullish_shift = (
            self._previous_bearish_price is not None
            and self._highest_bearish_price is not None
            and close > self._previous_bearish_price
            and close > self._highest_bearish_price
        )

        if self._bullish_count >= 1:
            self._previous_bullish_price = self._lowest_bullish_price
        if self._bearish_count >= 1:
            self._previous_bearish_price = self._highest_bearish_price

        self._highs.append(high)
        self._lows.append(low)
        if high >= max(self._highs):
            self._touched_upper_liquidity = True
        if low <= min(self._lows):
            self._touched_lower_liquidity = True

        bullish_signal = bullish_shift and self._touched_lower_liquidity and not self._locked_bullish
        bearish_signal = bearish_shift and self._touched_upper_liquidity and not self._locked_bearish

        if bullish_signal:
            self._locked_bullish = True
            self._touched_lower_liquidity = False
            self._bars_since_liquidity_signal = 0
        if bearish_signal:
            self._locked_bearish = True
            self._touched_upper_liquidity = False
            self._bars_since_liquidity_signal = 0

        if self._bars_since_liquidity_signal is not None:
            self._bars_since_liquidity_signal += 1
            if self._bars_since_liquidity_signal >= 3:
                self._locked_bullish = False
                self._locked_bearish = False
        if self._touched_lower_liquidity:
            self._locked_bullish = False
        if self._touched_upper_liquidity:
            self._locked_bearish = False

        if not trade:
            return None
        return {"bullish": bullish_signal, "bearish": bearish_signal}

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_breached(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        """Source tick stop from the actual average fill; unknown entry fails closed."""
        if not is_long and not is_short:
            return False
        if self._entry_price is None or self.instrument is None:
            return True
        stop_distance = int(self.config.stop_loss_pips) * self.instrument.price_increment.as_double()
        if is_long:
            return close <= self._entry_price - stop_distance
        return close >= self._entry_price + stop_distance

    def _latch_risk_exit(self, has_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._entry_price = None
        self._position_side = None
        if not self._has_pending():
            self._exit_pending = False

    def _should_exit(
        self,
        signals: dict[str, bool],
        close: float,
        *,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        if is_long and signals["bearish"]:
            return True
        if is_short and signals["bullish"]:
            return True
        if self._entry_price is None or self.instrument is None:
            return False

        tick = self.instrument.price_increment.as_double()
        stop_distance = int(self.config.stop_loss_pips) * tick
        take_distance = int(self.config.take_profit_pips) * tick
        if is_long and close <= self._entry_price - stop_distance:
            return True
        if is_short and close >= self._entry_price + stop_distance:
            return True
        if not self.config.enable_take_profit:
            return False
        if is_long and close >= self._entry_price + take_distance:
            return True
        return is_short and close <= self._entry_price - take_distance

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, position_side: str) -> None:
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
        self._entry_price = price
        self._position_side = position_side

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
        self._highs.clear()
        self._lows.clear()
        self._bullish_count = 0
        self._bearish_count = 0
        self._lowest_bullish_price = None
        self._highest_bearish_price = None
        self._previous_bullish_price = None
        self._previous_bearish_price = None
        self._touched_lower_liquidity = False
        self._touched_upper_liquidity = False
        self._locked_bullish = False
        self._locked_bearish = False
        self._bars_since_liquidity_signal = None
        self._entry_price = None
        self._position_side = None

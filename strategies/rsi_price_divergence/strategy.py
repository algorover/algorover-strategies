"""RSI and price divergence strategy migrated from FMZ PineScript."""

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-price-divergence"


def _wilder_rsi(closes: list[float], period: int = 14) -> list[float | None]:
    """Return a Pine-compatible Wilder RSI series aligned with ``closes``."""
    result: list[float | None] = [None] * len(closes)
    if period < 1 or len(closes) <= period:
        return result

    gains = [max(closes[index] - closes[index - 1], 0.0) for index in range(1, len(closes))]
    losses = [max(closes[index - 1] - closes[index], 0.0) for index in range(1, len(closes))]
    average_gain = sum(gains[:period]) / period
    average_loss = sum(losses[:period]) / period

    def value() -> float:
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    result[period] = value()
    for index in range(period, len(gains)):
        average_gain = (average_gain * (period - 1) + gains[index]) / period
        average_loss = (average_loss * (period - 1) + losses[index]) / period
        result[index + 1] = value()
    return result


def _is_bearish_divergence(
    previous_price: float,
    latest_price: float,
    previous_rsi: float,
    latest_rsi: float,
    high_rsi_limit: int,
    high_rsi_limit_2: int,
    min_price_margin_pct: float,
    min_rsi_margin_pct: float,
) -> bool:
    """Return whether two confirmed tops reproduce the FMZ sell condition."""
    # The source exposes this input but comments it out of the bearish condition.
    _ = min_price_margin_pct
    rsi_threshold = latest_rsi * (1.0 + min_rsi_margin_pct / 100.0)
    return (
        latest_price > previous_price
        and previous_rsi > high_rsi_limit
        and latest_rsi > high_rsi_limit_2
        and previous_rsi > rsi_threshold
    )


def _is_bullish_divergence(
    previous_price: float,
    latest_price: float,
    previous_rsi: float,
    latest_rsi: float,
    low_rsi_limit: int,
    low_rsi_limit_2: int,
    min_price_margin_pct: float,
    min_rsi_margin_pct: float,
) -> bool:
    """Return whether two confirmed bottoms reproduce the FMZ buy condition."""
    price_threshold = latest_price * (1.0 + min_price_margin_pct / 100.0)
    rsi_threshold = latest_rsi * (1.0 - min_rsi_margin_pct / 100.0)
    return (
        previous_price > price_threshold
        and previous_rsi < low_rsi_limit
        and latest_rsi < low_rsi_limit_2
        and previous_rsi < rsi_threshold
    )


def _divergence_signal(
    closes: list[float],
    sensitivity: int,
    high_rsi_limit: int,
    high_rsi_limit_2: int,
    low_rsi_limit: int,
    low_rsi_limit_2: int,
    min_price_margin_pct: float,
    min_rsi_margin_pct: float,
) -> int:
    """Return 1 for the current bullish divergence, -1 for bearish, or 0."""
    if sensitivity < 2 or len(closes) < max(15, sensitivity + 3):
        return 0
    rsi_values = _wilder_rsi(closes)
    tops: list[tuple[float, float]] = []
    bottoms: list[tuple[float, float]] = []
    current_signal = 0

    # Each candidate is confirmed after two right-side bars, matching the source.
    for end_index in range(sensitivity + 2, len(closes)):
        pivot_index = end_index - sensitivity
        if pivot_index < 2 or pivot_index + 2 > end_index:
            continue
        pivot_rsi = rsi_values[pivot_index]
        if pivot_rsi is None:
            continue
        neighbors = (
            closes[pivot_index - 2],
            closes[pivot_index - 1],
            closes[pivot_index + 1],
            closes[pivot_index + 2],
        )
        is_top = all(value < closes[pivot_index] for value in neighbors)
        is_bottom = all(value > closes[pivot_index] for value in neighbors)
        signal = 0
        if is_top:
            tops.append((closes[pivot_index], pivot_rsi))
            if len(tops) >= 2 and _is_bearish_divergence(
                tops[-2][0],
                tops[-1][0],
                tops[-2][1],
                tops[-1][1],
                high_rsi_limit,
                high_rsi_limit_2,
                min_price_margin_pct,
                min_rsi_margin_pct,
            ):
                signal = -1
        if is_bottom:
            bottoms.append((closes[pivot_index], pivot_rsi))
            if len(bottoms) >= 2 and _is_bullish_divergence(
                bottoms[-2][0],
                bottoms[-1][0],
                bottoms[-2][1],
                bottoms[-1][1],
                low_rsi_limit,
                low_rsi_limit_2,
                min_price_margin_pct,
                min_rsi_margin_pct,
            ):
                signal = 1
        current_signal = signal if end_index == len(closes) - 1 else 0
    return current_signal


def _risk_exit(
    is_long: bool,
    entry_price: float,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> str | None:
    """Return the first intrabar risk exit using TradingView's OHLC path rule."""
    stop_price = entry_price * (1.0 - stop_loss_pct / 100.0 if is_long else 1.0 + stop_loss_pct / 100.0)
    target_price = entry_price * (1.0 + take_profit_pct / 100.0 if is_long else 1.0 - take_profit_pct / 100.0)
    stop_hit = bar_low <= stop_price if is_long else bar_high >= stop_price
    target_hit = bar_high >= target_price if is_long else bar_low <= target_price
    if stop_hit and target_hit:
        high_first = abs(bar_open - bar_high) < abs(bar_open - bar_low)
        if is_long:
            return "take_profit" if high_first else "stop_loss"
        return "stop_loss" if high_first else "take_profit"
    if stop_hit:
        return "stop_loss"
    if target_hit:
        return "take_profit"
    return None


class RsiPriceDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    high_rsi_limit: int = 70
    high_rsi_limit_2: int = 68
    low_rsi_limit: int = 22
    low_rsi_limit_2: int = 25
    min_price_margin_pct: float = 0.0
    min_rsi_margin_pct: float = 0.0
    sensitivity: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 4.7
    take_profit_pct: PositiveFloat = 11.5
    warmup_days: PositiveInt = 1
    enable_long: bool = True
    enable_short: bool = True
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiPriceDivergence(Strategy):
    """Trade confirmed close-price fractals with RSI divergence.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending (the port closed and
    opened in the same bar). The source stop, or a net position without a strategy position
    record, cancels orders and latches reduce-only closes until actually flat with nothing
    pending; no entry on that path. After a restart the stop and target are rebuilt from the
    actual average fill.
    """

    def __init__(self, config: RsiPriceDivergenceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=10_000)
        self._entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_position = self.portfolio.is_net_long(self.config.instrument_id)
        short_position = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = long_position or short_position
        if not in_position:
            self._entry_price = None
        elif self._entry_price is None:
            # Restart: rebuild the stop and target from the actual average fill.
            self._entry_price = self._average_entry()
            if self._entry_price is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            long_position = short_position = False
        if self._entry_price is not None and (long_position or short_position):
            exit_reason = _risk_exit(
                long_position,
                self._entry_price,
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
                float(self.config.stop_loss_pct),
                float(self.config.take_profit_pct),
            )
            if exit_reason == "stop_loss":
                self._entry_price = None
                self._latch_exit(True)
                return
            if exit_reason is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                return
        if self._has_pending():
            return
        closes = [item.close.as_double() for item in self._bars]
        signal = _divergence_signal(
            closes,
            int(self.config.sensitivity),
            self.config.high_rsi_limit,
            self.config.high_rsi_limit_2,
            self.config.low_rsi_limit,
            self.config.low_rsi_limit_2,
            self.config.min_price_margin_pct,
            self.config.min_rsi_margin_pct,
        )
        close = bar.close.as_double()
        if signal > 0:
            if short_position:
                if self.config.enable_long:
                    self._flip(OrderSide.BUY, close)
                elif self.config.enable_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.enable_long and not long_position:
                self._enter(OrderSide.BUY, close)
        elif signal < 0:
            if long_position:
                if self.config.enable_short:
                    self._flip(OrderSide.SELL, close)
                elif self.config.enable_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.enable_short and not short_position:
                self._enter(OrderSide.SELL, close)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        open_orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight_orders = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return bool(open_orders or inflight_orders)

    def _enter(self, side: OrderSide, price: float) -> None:
        if self.instrument is None:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_price = price

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._entry_price = None
        self._exit_pending = False
        self._deferred_entry = None

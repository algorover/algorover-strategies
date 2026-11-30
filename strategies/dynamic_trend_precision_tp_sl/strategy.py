from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "dynamic-trend-precision-tp-sl"


@dataclass(frozen=True)
class _PriceBar:
    open: float
    high: float
    low: float
    close: float


class _PineEma:
    """Reproduce Pine's SMA-seeded EMA for one numeric stream."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def _evaluate_signal(
    bars: tuple[_PriceBar, _PriceBar, _PriceBar],
    trend_ema: float,
    range_threshold: float,
) -> tuple[bool, bool]:
    """Return ``(buy, sell)`` using the executable Pine conditions exactly."""

    oldest, previous, current = bars
    oldest_body = abs(oldest.close - oldest.open)
    previous_body = abs(previous.close - previous.open)
    current_body = abs(current.close - current.open)
    current_range = current.high - current.low

    buy = (
        current.close > trend_ema
        and oldest.close > oldest.open
        and previous.close > previous.open
        and current.close > current.open
        and oldest_body > previous_body
        and current_body > previous_body
        and current.close > previous.close > oldest.close
        and current_range > range_threshold
    )
    sell = (
        current.close < trend_ema
        and oldest.close < oldest.open
        and previous.close < previous.open
        and current.close < current.open
        and oldest_body > previous_body
        and current_body > previous_body
        and current.close < previous.close < oldest.close
        and current_range > range_threshold
    )
    return buy, sell


class DynamicTrendPrecisionTpSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    filter_number: PositiveFloat = 1.5
    ema_trend_period: PositiveInt = 50
    lookback_period: PositiveInt = 20
    warmup_days: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicTrendPrecisionTpSl(Strategy):
    """Daily momentum strategy with EMA trend and close-triggered structure exits.

    The range filter is ``filter_number * EMA(high - low, 50)``. Entry levels
    include the signal bar, matching Pine's ``ta.highest`` and ``ta.lowest``.
    Take-profit and stop-loss checks use closing prices rather than intrabar
    touches, and long and short level state remains independent.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders. Structure exits
    latch (cancel open orders, keep closing reduce-only) until flat with nothing pending;
    a position without levels (restart or same-bar clear) rebuilds them from the current
    rolling window.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, level rebuild,
    close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicTrendPrecisionTpSlConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.lookback_period < 1:
            raise ValueError("lookback_period must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[_PriceBar] = deque(maxlen=3)
        self._highs: deque[float] = deque(maxlen=int(config.lookback_period))
        self._lows: deque[float] = deque(maxlen=int(config.lookback_period))
        self._range_ema = _PineEma(50)
        self._trend_ema = _PineEma(int(config.ema_trend_period))
        self._long_target: float | None = None
        self._long_stop: float | None = None
        self._short_target: float | None = None
        self._short_stop: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_history(self._to_price_bar(data))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        current = self._to_price_bar(bar)
        trend_ema, range_ema = self._update_history(current)
        if (is_long or is_short) and self._average_entry() is None:
            # Net position without a strategy position record: exit rather than hold.
            self._latch_exit(True)
            return
        if is_long and (self._long_target is None or self._long_stop is None):
            self._long_target = max(self._highs)
            self._long_stop = min(self._lows)
        if is_short and (self._short_target is None or self._short_stop is None):
            self._short_target = min(self._lows)
            self._short_stop = max(self._highs)
        if trend_ema is None or range_ema is None or len(self._bars) < 3:
            return

        buy, sell = _evaluate_signal(
            tuple(self._bars),  # type: ignore[arg-type]
            trend_ema,
            float(self.config.filter_number) * range_ema,
        )
        if buy:
            self._long_target = max(self._highs)
            self._long_stop = min(self._lows)
            self._enter_if_needed(OrderSide.BUY, current.close, is_long=is_long, is_short=is_short)
        if sell:
            self._short_target = min(self._lows)
            self._short_stop = max(self._highs)
            self._enter_if_needed(OrderSide.SELL, current.close, is_long=is_long, is_short=is_short)

        long_exit = self._long_target is not None and (
            current.close >= self._long_target
            or (self._long_stop is not None and current.close <= self._long_stop)
        )
        short_exit = self._short_target is not None and (
            current.close <= self._short_target
            or (self._short_stop is not None and current.close >= self._short_stop)
        )
        if long_exit:
            if is_long:
                self._latch_exit(True)
            self._long_target = None
            self._long_stop = None
        if short_exit:
            if is_short:
                self._latch_exit(True)
            self._short_target = None
            self._short_stop = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    @staticmethod
    def _to_price_bar(bar: Bar) -> _PriceBar:
        return _PriceBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _update_history(self, bar: _PriceBar) -> tuple[float | None, float | None]:
        """Update rolling state and return ``(trend_ema, range_ema)``."""

        self._bars.append(bar)
        self._highs.append(bar.high)
        self._lows.append(bar.low)
        trend_ema = self._trend_ema.update(bar.close)
        range_ema = self._range_ema.update(bar.high - bar.low)
        return trend_ema, range_ema

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_if_needed(
        self, side: OrderSide, price: float, *, is_long: bool, is_short: bool,
    ) -> None:
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if self._exit_pending or self._deferred_entry is not None:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._highs.clear()
        self._lows.clear()
        self._range_ema.reset()
        self._trend_ema.reset()
        self._long_target = None
        self._long_stop = None
        self._short_target = None
        self._short_stop = None
        self._exit_pending = False
        self._deferred_entry = None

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


class _DailyClosePivotTracker:
    """Pine ``pivothigh/pivotlow`` on daily close with forward-filled levels."""

    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.right = right
        self._closes: deque[float] = deque()
        self.support: float | None = None
        self.resistance: float | None = None

    def update(self, close: float) -> None:
        ph_raw = None
        pl_raw = None
        self._closes.append(close)
        if len(self._closes) >= self.left + self.right + 1:
            closes = list(self._closes)
            center = len(closes) - 1 - self.right
            start = center - self.left
            end = center + self.right + 1
            center_close = closes[center]
            if center_close == max(closes[start:end]):
                ph_raw = center_close
            if center_close == min(closes[start:end]):
                pl_raw = center_close
        if ph_raw is not None:
            self.support = ph_raw
        if pl_raw is not None:
            self.resistance = pl_raw

    def reset(self) -> None:
        self._closes.clear()
        self.support = None
        self.resistance = None


class DailyPivotSrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 7
    pivot_right: PositiveInt = 7
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.95
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 90


class DailyPivotSrFlip(Strategy):
    """Daily close pivots drive hourly breakout entries and mid-zone exits.

    FMZ index 3425 (基于支撑位和阻力位的技术分析交易策略-Trading-Strategy-Based-on-Support-and-Resistance-Levels-Using-Technical-Analysis.md).
    Pine assigns ``support = pivot_high`` and ``resistance = pivot_low`` (variable
    names inverted vs convention). Long when ``close > resistance``; short when
    ``close < support and high[1] < support``; exit when price sits between the
    two levels. Long/short are separate Pine ``if`` blocks (short may flip long).
    Source ``request.security(..., D, close)`` on ``period: 1h`` → hourly signal
    bars with native daily pivot feed. Review 2026-08-14: split short from elif.
    """

    def __init__(self, config: DailyPivotSrFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._pivots = _DailyClosePivotTracker(int(config.pivot_left), int(config.pivot_right))
        self._prev_high: float | None = None

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            aggregated.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._pivots.update(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._pivots.update(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        support = self._pivots.support
        resistance = self._pivots.resistance
        high = bar.high.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        self._prev_high = high

        if trade and self._holding_limit_reached():
            return
        if support is None or resistance is None or prev_high is None:
            return

        long_cond = close > resistance
        short_cond = close < support and prev_high < support
        exit_cond = close < resistance and close > support

        if not trade or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if exit_cond:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # Pine evaluates long then short as separate if-blocks (short can flip long).
        if long_cond:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, close)
                is_long = True
        if short_cond:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if not is_short:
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
                strategy_slug="daily-monthly-sma-cross-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-monthly-sma-cross-flip", instrument_id=str(self.config.instrument_id),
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
        if self.daily_composite_bar_type is None:
            self.unsubscribe_bars(self.daily_bar_type)
        else:
            self.unsubscribe_bars(self.daily_composite_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._pivots.reset()
        self._prev_high = None

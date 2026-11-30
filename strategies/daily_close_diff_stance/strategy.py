from __future__ import annotations

from datetime import datetime, timezone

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


class DailyCloseDiffStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_diff_threshold: PositiveFloat = 0.004
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.61
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 30


class DailyCloseDiffStance(Strategy):
    """Sticky long/short stance from daily close percentage change.

    FMZ index 3435 (Closing-Price-Difference-Based-Short-term-Trading-Strategy.md).
    ``buying`` sticky state: long when ``closeDiff > threshold``, short when
    ``closeDiff < -threshold``, else hold prior stance. Daily closes tracked on
    ``2-HOUR-LAST-EXTERNAL`` bars (source ``period: 2h``). Pine ``security(D)``
    repaints intraday; port uses rolling same-day close vs prior completed day.
    Managed capital-fraction sizing replaces Pine sizing.

    Changelog 2026-08-14: initial port; intraday daily-close approximation documented.
    """

    def __init__(self, config: DailyCloseDiffStanceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._day_key: int | None = None
        self._today_close = 0.0
        self._yesterday_close: float | None = None
        self._buying: bool | None = None
        self._desired = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        from datetime import timedelta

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
        holding_exit = self._holding_limit_reached()
        self._advance(bar, trade=not holding_exit)

    def _day_id(self, bar: Bar) -> int:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.year * 10000 + ts.month * 100 + ts.day

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        day = self._day_id(bar)
        if self._day_key is None:
            self._day_key = day
            self._today_close = close
            return None
        if day != self._day_key:
            self._yesterday_close = self._today_close
            self._day_key = day
        self._today_close = close

        if self._yesterday_close is None or self._yesterday_close <= 0.0:
            return None

        close_diff = (self._today_close - self._yesterday_close) / self._yesterday_close
        threshold = float(self.config.price_diff_threshold)
        if close_diff > threshold:
            buying = True
        elif close_diff < -threshold:
            buying = False
        elif self._buying is not None:
            buying = self._buying
        else:
            return None
        self._buying = buying

        desired = 1 if buying else -1
        if desired == self._desired:
            return desired
        self._desired = desired
        if trade and not self._has_pending():
            self._rebalance(desired, close)
        return desired

    def _rebalance(self, desired: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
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
                strategy_slug="daily-close-diff-stance", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-close-diff-stance", instrument_id=str(self.config.instrument_id),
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
        self._day_key = None
        self._today_close = 0.0
        self._yesterday_close = None
        self._buying = None
        self._desired = 0

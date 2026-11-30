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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema5-alert-breakdown-short"


def risk_size_multiplier(
    *, risk_pct: float, stop_distance: float, price: float, order_fraction: float,
) -> float:
    """Map the source fixed-risk sizing onto a bounded multiplier of ``order_fraction``.

    The source quantity is ``equity x risk_pct% / stop_distance``; as a fraction of the
    managed budget at ``price`` that is ``(risk_pct / 100) / (stop_distance / price)``,
    which yields the same quantity at any price. The multiplier is capped at 1 so an
    opening order never exceeds ``order_fraction`` of the budget.
    """
    if stop_distance <= 0.0 or price <= 0.0:
        return 0.0
    risk_fraction = (risk_pct / 100.0) / (stop_distance / price)
    return min(risk_fraction / order_fraction, 1.0)


class Ema5AlertBreakdownShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 5
    risk_per_trade_pct: PositiveFloat = 0.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema5AlertBreakdownShort(Strategy):
    """EMA alert-candle breakdown short with 1:1 bracket.

    FMZ index 4637 (指数移动平均突破倒轨交易系统-Exponential-Moving-Average-Breakout-
    Reversal-Trading-System.md). Alert when current bar clears EMA(5) after three prior bars
    touched it; short on break below alert low; stop at alert high; take-profit at 1:1 risk.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Fixed-dollar risk → ``risk_per_trade_pct``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source risk sizing becomes a bounded
    ``strategy_size_multiplier``: order notional is ``initial_capital x leverage x
    min(risk fraction, order_fraction)`` with risk fraction
    ``(risk_per_trade_pct / 100) / (stop distance / close)``. The alert-high stop and 1:1
    target are checked on completed bars; a hit, a short without an armed bracket
    (restart), a net position without a strategy position record, or an unexpected long
    latches (cancel open orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing with bounded risk multiplier,
    bracket exit latch.
    """

    def __init__(self, config: Ema5AlertBreakdownShortConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.risk_per_trade_pct > 100.0:
            raise ValueError("risk_per_trade_pct must be less than or equal to 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._touch_history: deque[bool] = deque(maxlen=4)
        self._alert_active = False
        self._alert_low = 0.0
        self._alert_high = 0.0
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        short_trigger = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_exit(high, low, is_short=is_short)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                if short_trigger:
                    # The source consumed the alert on this bar; no entry while exiting.
                    self._alert_active = False
                return
            is_short = in_position = False
        if self._has_pending():
            return

        if short_trigger and not is_short:
            entry = self._alert_low
            stop = self._alert_high
            risk = stop - entry
            if risk > 0.0:
                self._stop_price = stop
                self._take_profit_price = entry - risk
                multiplier = risk_size_multiplier(
                    risk_pct=float(self.config.risk_per_trade_pct), stop_distance=risk,
                    price=close, order_fraction=float(self.config.order_fraction),
                )
                qty = self._qty(close, multiplier) if multiplier > 0.0 else None
                if qty is not None:
                    self.submit_order(
                        self.order_factory.market(
                            instrument_id=trade_id,
                            order_side=OrderSide.SELL,
                            quantity=qty,
                        ),
                    )
            self._alert_active = False

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._clear_bracket()

    def _bracket_exit(self, high: float, low: float, *, is_short: bool) -> bool:
        if not is_short:
            # Short-only strategy: an unexpected long is closed, never held.
            return True
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # Bracket not armed (e.g. restart): exit rather than hold without a stop.
            return True
        hit = high >= self._stop_price or low <= self._take_profit_price
        if hit:
            self._clear_bracket()
        return hit

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._ema.update_raw(bar.close.as_double())
        if not trade or not self._ema.initialized:
            if self._ema.initialized:
                ema_val = float(self._ema.value)
                self._touch_history.append(low <= ema_val)
            return False

        ema_val = float(self._ema.value)
        touches = low <= ema_val
        short_trigger = self._alert_active and low < self._alert_low
        self._touch_history.append(touches)
        if len(self._touch_history) == 4:
            t0, t1, t2, t3 = list(self._touch_history)
            alert_candle = (not t3) and t2 and t1 and t0
            if alert_candle:
                self._alert_low = low
                self._alert_high = high
                self._alert_active = True
            elif not short_trigger and not t3:
                self._alert_low = low
                self._alert_high = high
                self._alert_active = True
        return short_trigger

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction, strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema.reset()
        self._touch_history.clear()
        self._alert_active = False
        self._alert_low = 0.0
        self._alert_high = 0.0
        self._clear_bracket()

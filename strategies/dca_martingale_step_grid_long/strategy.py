from __future__ import annotations

import math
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


def safety_order_fraction(base_fraction: float, multiplier: float, safety_count: int) -> float:
    """Return the safety leg fraction after Martingale scaling."""
    return base_fraction * math.pow(multiplier, float(safety_count))


def next_safety_price(
    *,
    next_order_price: float,
    price_step_pct: float,
    step_multiplier: float,
    safety_count: int,
) -> float:
    """Advance the dynamic grid trigger after a filled safety order."""
    step = price_step_pct * math.pow(step_multiplier, float(safety_count))
    return next_order_price * (1.0 - step)


class DcaMartingaleStepGridLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_step_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.01
    safety_order_ratio: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.042
    max_safety_orders: PositiveInt = 5
    amount_multiplier: PositiveFloat = 2.0
    step_multiplier: PositiveFloat = 1.5
    stop_loss_enabled: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    start_condition: str = "Instantly"
    warmup_days: PositiveInt = 5


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._pending_gain = 0.0
        self._pending_loss = 0.0
        self._pending_count = 0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gain += gain
            self._pending_loss += loss
            self._pending_count += 1
            if self._pending_count < self._length:
                return None
            self._avg_gain = self._pending_gain / self._length
            self._avg_loss = self._pending_loss / self._length
        else:
            self._avg_gain = (self._avg_gain * (self._length - 1) + gain) / self._length
            self._avg_loss = (self._avg_loss * (self._length - 1) + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class DcaMartingaleStepGridLong(Strategy):
    """Long-only DCA cycle with Martingale safety legs and expanding grid steps.

    FMZ index 5239 (Adaptive-Cost-Average-Dynamic-Grid-Strategy-Advanced-Quantitative-Trading-System-Based-on-DCA-and-Martingale-Principles.md).
    Pine starts a cycle on Instantly/Price/RSI, adds safety buys when ``low <= nextOrderPrice``
    with ``safetyOrder * multiplier^count`` notional, exits all at average-cost take profit or
    optional stop loss. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; limit safety orders
    approximated at bar close when the low tags the trigger. RSI start uses daily RSI as the
    bar-only substitute for the source ``3`` minute ``request.security`` feed.
    Changelog 2026-08-20 review: TP/SL before pending gate; Wilder RSI + ``crossunder(30)`` start.
    """

    def __init__(self, config: DcaMartingaleStepGridLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 100")
        if config.start_condition not in {"Instantly", "Price", "RSI"}:
            raise ValueError(f"Unsupported start condition: {config.start_condition}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cycle_active = False
        self._exit_pending = False
        self._avg_price = 0.0
        self._safety_count = 0
        self._next_order_price = 0.0
        self._entry_price = 0.0
        self._rsi = _WilderRsi(14)
        self._prev_rsi: float | None = None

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
            self._update_rsi(data.close.as_double(), track_prev=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_rsi = self._prev_rsi
        rsi = self._update_rsi(close)

        if self._exit_pending:
            if self.portfolio.is_net_long(self.config.instrument_id) or self._has_pending():
                self._close_cycle()
                return
            self._exit_pending = False
            self._cycle_active = False
            self._avg_price = 0.0
            self._safety_count = 0
            self._next_order_price = 0.0
            self._entry_price = 0.0
            return

        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if positions:
            self._avg_price = float(positions[0].avg_px_open)
        if self._cycle_active and positions:
            tp_level = self._avg_price * (1.0 + float(self.config.take_profit_pct) / 100.0)
            if high >= tp_level:
                self._close_cycle()
                return

            if self.config.stop_loss_enabled:
                sl_level = self._avg_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                if low <= sl_level:
                    self._close_cycle()
                    return

        if self._has_pending():
            return

        if not self._cycle_active:
            if self._start_condition_met(close, low, rsi, prev_rsi):
                self._start_cycle(close)
            return

        if (
            self._safety_count < int(self.config.max_safety_orders)
            and low <= self._next_order_price
        ):
            next_count = self._safety_count + 1
            fraction = safety_order_fraction(
                float(self.config.order_fraction) * float(self.config.safety_order_ratio),
                float(self.config.amount_multiplier),
                next_count,
            )
            if self._buy(fraction, close):
                self._safety_count = next_count
                self._next_order_price = next_safety_price(
                    next_order_price=self._next_order_price,
                    price_step_pct=float(self.config.price_step_pct) / 100.0,
                    step_multiplier=float(self.config.step_multiplier),
                    safety_count=self._safety_count,
                )

    def _start_condition_met(
        self,
        close: float,
        low: float,
        rsi: float | None,
        prev_rsi: float | None,
    ) -> bool:
        mode = self.config.start_condition
        if mode == "Instantly":
            return True
        if mode == "Price":
            trigger = low * (1.0 - float(self.config.price_step_pct) / 100.0)
            return close <= trigger
        if rsi is None or prev_rsi is None:
            return False
        return prev_rsi >= 30.0 and rsi < 30.0

    def _start_cycle(self, close: float) -> None:
        if not self._buy(float(self.config.order_fraction), close):
            return
        self._cycle_active = True
        self._avg_price = close
        self._entry_price = close
        self._safety_count = 0
        self._next_order_price = close * (1.0 - float(self.config.price_step_pct) / 100.0)

    def _close_cycle(self) -> None:
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _buy(self, fraction: float, price: float) -> bool:
        assert self.instrument is not None
        quantity = self._qty(price, fraction=fraction)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float, *, fraction: float | None = None):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction if fraction is None else fraction,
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
                strategy_slug="dca-martingale-step-grid-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dca-martingale-step-grid-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _update_rsi(self, close: float, *, track_prev: bool = True) -> float | None:
        rsi = self._rsi.update(close)
        if rsi is None:
            return None
        if track_prev:
            self._prev_rsi = rsi
        return rsi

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
        self._cycle_active = False
        self._exit_pending = False
        self._avg_price = 0.0
        self._safety_count = 0
        self._next_order_price = 0.0
        self._entry_price = 0.0
        self._prev_rsi = None
        self._rsi = _WilderRsi(14)

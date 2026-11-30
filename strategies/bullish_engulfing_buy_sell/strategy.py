from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class BullishEngulfingSignal:
    """Return the completed-bar entry decision and current averages."""

    enter_long: bool
    body_average: float
    trend_average: float


class BullishEngulfingModel:
    """Evaluate the source Pine expressions on completed OHLC bars."""

    def __init__(self, body_length: int = 14, trend_length: int = 50) -> None:
        if body_length < 1 or trend_length < 1:
            raise ValueError("average lengths must be positive")
        self.body_length = body_length
        self.trend_length = trend_length
        self._bodies: deque[float] = deque(maxlen=body_length)
        self._closes: deque[float] = deque(maxlen=trend_length)
        self._body_average: float | None = None
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._previous_body: float | None = None
        self._previous_body_average: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> BullishEngulfingSignal | None:
        """Append one bar and return a signal after both averages initialize."""
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("bar prices are inconsistent")
        body = abs(close - open_price)
        self._bodies.append(body)
        self._closes.append(close)
        if self._body_average is None and len(self._bodies) == self.body_length:
            self._body_average = sum(self._bodies) / self.body_length
        elif self._body_average is not None:
            alpha = 2.0 / (self.body_length + 1.0)
            self._body_average = alpha * body + (1.0 - alpha) * self._body_average

        signal = None
        if self._body_average is not None and len(self._closes) == self.trend_length:
            trend_average = sum(self._closes) / self.trend_length
            previous_black = (
                self._previous_open is not None
                and self._previous_close is not None
                and self._previous_open > self._previous_close
            )
            previous_small = (
                self._previous_body is not None
                and self._previous_body_average is not None
                and self._previous_body < self._previous_body_average
            )
            engulfed = (
                self._previous_open is not None
                and self._previous_close is not None
                and close >= self._previous_open
                and open_price <= self._previous_close
                and (close > self._previous_open or open_price < self._previous_close)
            )
            signal = BullishEngulfingSignal(
                enter_long=(
                    close < trend_average
                    and close > open_price
                    and body > self._body_average
                    and previous_black
                    and previous_small
                    and engulfed
                ),
                body_average=self._body_average,
                trend_average=trend_average,
            )

        self._previous_open = open_price
        self._previous_close = close
        self._previous_body = body
        self._previous_body_average = self._body_average
        return signal

    def reset(self) -> None:
        """Restore the model to its pre-data state."""
        self.__init__(self.body_length, self.trend_length)


def equity_exit(
    entry_equity: float,
    current_equity: float,
    profit_percent: float = 1.0,
    stop_loss_percent: float = 1.0,
) -> bool:
    """Return whether source equity crossed either fixed entry-equity boundary."""
    profit_level = entry_equity * (1.0 + profit_percent / 100.0)
    stop_level = entry_equity * (1.0 - stop_loss_percent / 100.0)
    return current_equity >= profit_level or current_equity <= stop_level


class BullishEngulfingBuySellStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 436752 configuration with the original numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    body_length: PositiveInt = 14
    trend_length: PositiveInt = 50
    profit_percent: PositiveFloat = 1.0
    stop_loss_percent: PositiveFloat = 1.0
    order_size_percent: PositiveFloat = 2.0
    initial_equity: PositiveFloat = 50000.0
    commission_percent: PositiveFloat = 0.07
    warmup_days: PositiveInt = 50
    trade_start_ns: PositiveInt = 1


class BullishEngulfingBuySellStrategy(Strategy):
    """Preserve the source long-only engulfing entry and equity exits."""

    def __init__(self, config: BullishEngulfingBuySellStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.model = BullishEngulfingModel(config.body_length, config.trend_length)
        self._entry_equity: float | None = None
        self._entry_price: float | None = None
        self._entry_quantity: float | None = None
        self._entry_commission = 0.0
        self._realized_equity = float(config.initial_equity)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal = self.model.update(open_price, high, low, close)
        if not allow_orders or signal is None:
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            if self._entry_equity is None or self._entry_price is None or self._entry_quantity is None:
                return
            current_equity = (
                self._realized_equity
                - self._entry_commission
                + (close - self._entry_price) * self._entry_quantity
            )
            if equity_exit(
                self._entry_equity,
                current_equity,
                float(self.config.profit_percent),
                float(self.config.stop_loss_percent),
            ):
                exit_commission = close * self._entry_quantity * float(self.config.commission_percent) / 100.0
                self._realized_equity = current_equity - exit_commission
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_equity = None
                self._entry_price = None
                self._entry_quantity = None
                self._entry_commission = 0.0
            return
        if not signal.enter_long or self._has_pending_orders():
            return
        self._submit_entry(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, close: float) -> None:
        """Submit the source order-size percentage as base-asset quantity."""
        assert self.instrument is not None
        raw_quantity = float(self.config.initial_equity) * float(self.config.order_size_percent) / 100.0 / close
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_equity = self._realized_equity
        self._entry_price = close
        self._entry_quantity = float(quantity)
        self._entry_commission = close * self._entry_quantity * float(self.config.commission_percent) / 100.0

    def _managed_quantity(self, price: float):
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
                strategy_slug="bullish-engulfing-buy-sell", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bullish-engulfing-buy-sell", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._entry_equity = None
        self._entry_price = None
        self._entry_quantity = None
        self._entry_commission = 0.0
        self._realized_equity = float(self.config.initial_equity)

        return True

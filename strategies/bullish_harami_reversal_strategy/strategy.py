from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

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
class Candle:
    """Return structure containing the four prices needed by the pattern."""

    open: float
    high: float
    low: float
    close: float


class BullishHaramiReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ bullish Harami reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    take_profit_points: PositiveFloat = 60.0
    stop_loss_points: PositiveFloat = 18.0
    min_body_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


def is_bullish_harami(previous: Candle, current: Candle, min_body_size: float) -> bool:
    """Return whether two completed candles match the original FMZ condition."""

    previous_body = previous.open - previous.close
    current_body = current.close - current.open
    return (
        abs(current.close - current.open) >= min_body_size
        and previous.open > previous.close
        and current.close > current.open
        and current.close <= previous.open
        and previous.close <= current.open
        and current_body < previous_body
    )


def exit_reason(
    candle: Candle,
    reference_price: float,
    stop_loss_points: float,
    take_profit_points: float,
) -> str | None:
    """Return the first FMZ exit condition reached by a completed bar."""

    if candle.low <= reference_price - stop_loss_points:
        return "stop_loss"
    if candle.high >= reference_price + take_profit_points:
        return "take_profit"
    return None


class BullishHaramiReversalStrategy(Strategy):
    """Long-only two-candle reversal strategy ported from FMZ strategy 426376."""

    def __init__(self, config: BullishHaramiReversalStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._previous_candle: Candle | None = None
        self._reference_price: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    @staticmethod
    def _to_candle(bar: Bar) -> Candle:
        """Convert a NautilusTrader bar into the pattern's price structure."""

        return Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._previous_candle = self._to_candle(data)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        current = self._to_candle(bar)
        previous = self._previous_candle
        self._previous_candle = current

        if self._reference_price is not None:
            reason = exit_reason(
                current,
                self._reference_price,
                float(self.config.stop_loss_points),
                float(self.config.take_profit_points),
            )
            if reason is not None and not self._exit_pending:
                self._close_position(reason)
            elif self._exit_pending and self._has_no_position_or_orders():
                self._clear_position_state()
            return

        if previous is None or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if not is_bullish_harami(previous, current, float(self.config.min_body_size)):
            return

        self._enter_long(current.close)

    def _enter_long(self, reference_price: float) -> None:
        """Submit the source strategy's fixed one-unit long entry."""

        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._reference_price = reference_price

    def _close_position(self, reason: str) -> None:
        """Close the long after a source stop or take-profit threshold is touched."""

        self.log.info(f"Closing bullish Harami position: {reason}")
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._exit_pending = True

    def _has_no_position_or_orders(self) -> bool:
        return (
            self.portfolio.is_flat(self.config.instrument_id)
            and not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_position_state(self) -> None:
        self._reference_price = None
        self._exit_pending = False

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
                strategy_slug="bullish-harami-reversal-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bullish-harami-reversal-strategy", instrument_id=str(self.config.instrument_id),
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
        self._previous_candle = None
        self._clear_position_state()

        return True

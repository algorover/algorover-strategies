from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Advance an EMA using the recursive initialization used by the source."""
    if period < 1:
        raise ValueError("period must be positive")
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


class BodySignals(NamedTuple):
    enter_long: bool
    enter_short: bool
    exit_position: bool


def body_signals(
    *,
    open_price: float,
    close_price: float,
    average_body: float,
    use_body: bool,
    position_side: int = 0,
    average_entry: float | None = None,
) -> BodySignals:
    """Return the source entry and profitable-exit signals for one closed bar.

    ``position_side`` is 1 for long, -1 for short, and 0 when flat.
    """
    direction = 1 if close_price > open_price else (-1 if close_price < open_price else 0)
    body = abs(close_price - open_price)
    body_passes = body > average_body or not use_body
    enter_long = direction == -1 and body_passes
    enter_short = direction == 1 and body_passes
    profitable = average_entry is not None and (
        (position_side > 0 and close_price > average_entry)
        or (position_side < 0 and close_price < average_entry)
    )
    exit_position = profitable and (
        (position_side > 0 and direction == 1)
        or (position_side < 0 and direction == -1)
    )
    return BodySignals(enter_long, enter_short, exit_position)


class CandlestickBodyDualThrustConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    body_avg_period: PositiveInt = 30
    allow_long: bool = True
    allow_short: bool = True
    use_body: bool = True
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class CandlestickBodyDualThrust(Strategy):
    """Trade against large candle bodies and exit profitable reversals.

    The FMZ source uses one-hour bars, an EMA of absolute candle-body length,
    long entries on large bearish bars, and short entries on large bullish
    bars. The source date window spans 1900 through 2100, so it does not
    constrain the requested backtest window. Pyramiding is disabled.
    """

    def __init__(self, config: CandlestickBodyDualThrustConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be at most 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._body_ema: float | None = None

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
            self._update_body_ema(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        average_body = self._update_body_ema(bar)
        if self._has_pending():
            return

        close_price = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = 1 if is_long else (-1 if is_short else 0)
        signals = body_signals(
            open_price=bar.open.as_double(),
            close_price=close_price,
            average_body=average_body,
            use_body=self.config.use_body,
            position_side=side,
            average_entry=self._average_entry(),
        )

        # The source closes profitable positions on an opposite-color bar.
        if signals.exit_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signals.enter_long and self.config.allow_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close_price)
        elif signals.enter_short and self.config.allow_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close_price)

    def _update_body_ema(self, bar: Bar) -> float:
        body = abs(bar.close.as_double() - bar.open.as_double())
        self._body_ema = ema_next(self._body_ema, body, int(self.config.body_avg_period))
        return self._body_ema

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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
                strategy_slug="candlestick-body-dual-thrust", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candlestick-body-dual-thrust", instrument_id=str(self.config.instrument_id),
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
        self._body_ema = None

        return True

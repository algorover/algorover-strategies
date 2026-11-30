from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def bear_power_value(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    prev_close: float,
) -> float:
    """Match Pine v2 Bear Power Strategy nested ``iff`` (``close[1] > open`` uses current open)."""
    if close < open_price:
        if prev_close > open_price:
            return max(close - open_price, high - low)
        return high - low
    if close > open_price:
        if prev_close > open_price:
            return max(prev_close - low, high - close)
        return max(open_price - low, high - close)
    upper_wick = high - close
    lower_wick = close - low
    if upper_wick > lower_wick:
        if prev_close > open_price:
            return max(prev_close - open_price, high - low)
        return high - low
    if upper_wick < lower_wick:
        return open_price - low
    if prev_close < open_price:
        return max(open_price - low, high - close)
    return high - low


class BearPowerStanceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sell_level: PositiveFloat = 10.0
    buy_level: PositiveFloat = 1.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 8.0


class BearPowerStanceFlip(Strategy):
    """Bear Power indicator sticky stance flips.

    FMZ index 3505 (Bear-Power-Strategy.md). Pine ``pos`` sticks at -1 when value
    exceeds ``SellLevel``, +1 when value is at or below ``BuyLevel``; ``strategy.entry``
    on each stance bar. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    ``notional_fraction`` replaces Pine sizing.
    """

    def __init__(self, config: BearPowerStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pos = 0
        self._prev_close: float | None = None
        self._pending_reversal_side: OrderSide | None = None
        self._bars_in_position = 0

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
        possig = self._advance(bar, trade=True)
        if possig is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            avg = float(positions[0].avg_px_open) if positions else None
            stop_fraction = float(self.config.stop_loss_pct) / 100.0
            stop_hit = avg is not None and (
                (is_long and close <= avg * (1.0 - stop_fraction))
                or (is_short and close >= avg * (1.0 + stop_fraction))
            )
            if stop_hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_in_position = 0
                self._pending_reversal_side = None
                return

        if self._pending_reversal_side is not None:
            if not self._has_pending() and not is_long and not is_short:
                self._enter(self._pending_reversal_side, close)
                self._pending_reversal_side = None
            return

        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_reversal_side = OrderSide.BUY
                self._bars_in_position = 0
                return
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_reversal_side = OrderSide.SELL
                self._bars_in_position = 0
                return
            self._enter(OrderSide.SELL, close)

    def _stance(self, value: float) -> int:
        if value > float(self.config.sell_level):
            pos = -1
        elif value <= float(self.config.buy_level):
            pos = 1
        else:
            pos = self._pos
        if self.config.trade_reverse:
            if pos == 1:
                pos = -1
            elif pos == -1:
                pos = 1
        self._pos = pos
        return pos

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_close is None:
            self._prev_close = close
            return None
        value = bear_power_value(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            prev_close=self._prev_close,
        )
        self._prev_close = close
        if not trade:
            return None
        return self._stance(value)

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
            self._bars_in_position = 0

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bear-power-stance-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bear-power-stance-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pos = 0
        self._prev_close = None
        self._pending_reversal_side = None
        self._bars_in_position = 0

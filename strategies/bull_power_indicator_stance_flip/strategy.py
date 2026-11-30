from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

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


def bull_power_indicator_value(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    prev_close: float,
) -> float:
    """Match Pine v2 Bull Power Strategy nested ``iff`` (``close[1]`` vs current ``open``)."""
    if close < open_price:
        if prev_close < open_price:
            return max(high - prev_close, close - low)
        return max(high - open_price, close - low)
    if close > open_price:
        if prev_close > open_price:
            return high - low
        return max(open_price - prev_close, high - low)
    upper_wick = high - close
    lower_wick = close - low
    if upper_wick > lower_wick:
        if prev_close < open_price:
            return max(high - prev_close, close - low)
        return high - open_price
    if upper_wick < lower_wick:
        if prev_close > open_price:
            return high - low
        return max(open_price - close, high - low)
    if prev_close > open_price:
        return max(high - open_price, close - low)
    if prev_close < open_price:
        return max(open_price - close, high - low)
    return high - low


class BullPowerIndicatorStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    sell_level: PositiveFloat = 40.0
    buy_level: PositiveFloat = 3.0
    trade_reverse: bool = False
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BullPowerIndicatorStanceFlip(Strategy):
    """Gimelfarb Bull Power indicator sticky long/short flip.

    FMZ index 4902 (Bull-Power-Trading-Strategy.md). Pine ``value`` from bar OHLC
    relations; sticky ``pos`` at -1 when ``value > SellLevel``, +1 when
    ``value <= BuyLevel``; ``strategy.entry`` long/short on ``possig``. Distinct
    from ``bear_power_stance_flip`` (index 3505) and ``elder_bull_power_stance_flip``
    (index 4124). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-20: update sticky ``pos`` during warmup bars (match Pine ``nz(pos[1])``).
    """

    def __init__(self, config: BullPowerIndicatorStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pos = 0
        self._prev_close: float | None = None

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

        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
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
        value = bull_power_indicator_value(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            prev_close=self._prev_close,
        )
        self._prev_close = close
        stance = self._stance(value)
        if not trade:
            return None
        return stance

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
                strategy_slug="bull-power-indicator-stance-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bull-power-indicator-stance-flip", instrument_id=str(self.config.instrument_id),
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
        self._pos = 0
        self._prev_close = None

        return True

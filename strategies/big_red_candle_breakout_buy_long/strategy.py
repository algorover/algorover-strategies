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


class BigRedCandleBreakoutBuyLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    min_range_pct: PositiveFloat = 0.00033
    stop_loss_pct: PositiveFloat = 0.00033
    take_profit_pct: PositiveFloat = 0.00083
    warmup_days: PositiveInt = 5
    max_total_exposure_fraction: PositiveFloat = 0.30


class BigRedCandleBreakoutBuyLong(Strategy):
    """Big red candle low-break rebound long with percent brackets.

    FMZ index 4349 (大红蜡烛突破买入策略-Big-Red-Candle-Breakout-Buy-Strategy.md).
    Pine: bearish bar with range >= ``bigRedCandlePoints`` sets anchor low; buy when
    a later bar dips below that low and closes green; ``strategy.exit`` stop/limit
    from entry close. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine point
    inputs (20/50) converted to ``_pct`` vs ~60k BTC (B-class). Pine equity-based
    quantity scaling omitted; fixed ``notional_fraction`` per platform convention.

    Changelog 2026-08-19: refresh stop/limit each bar from close like Pine
        ``strategy.exit`` (not fixed at entry).
    Changelog 2026-08-19: initial port.
    """

    def __init__(self, config: BigRedCandleBreakoutBuyLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._first_red_low: float | None = None
        self._red_anchor_active = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exited = self._check_brackets(close, low, high, is_long)

        state = self._advance(bar, trade=True)
        if state is None or is_long or exited:
            return
        if state.get("buy") and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            self._refresh_brackets(close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        bar_range = high - low
        min_range = close * float(self.config.min_range_pct)
        big_red = bar_range >= min_range and close < open_

        if big_red:
            self._first_red_low = low
            self._red_anchor_active = True

        buy = (
            self._red_anchor_active
            and self._first_red_low is not None
            and low < self._first_red_low
            and close > open_
        )
        if not trade:
            return {"buy": buy}
        return {"buy": buy}

    def _refresh_brackets(self, close: float) -> None:
        self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct))

    def _check_brackets(self, close: float, low: float, high: float, is_long: bool) -> bool:
        if not is_long:
            return False
        self._refresh_brackets(close)
        if self._stop_price > 0.0 and low <= self._stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return True
        if self._take_profit_price > 0.0 and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return True
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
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
                strategy_slug="big-red-candle-breakout-buy-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="big-red-candle-breakout-buy-long",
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
        self._first_red_low = None
        self._red_anchor_active = False
        self._clear_brackets()

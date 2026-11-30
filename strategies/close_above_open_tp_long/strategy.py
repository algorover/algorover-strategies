from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CloseAboveOpenTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.005
    warmup_days: int = 30


class CloseAboveOpenTpLong(Strategy):
    """Long on bullish close-over-open with percent take-profit bracket.

    FMZ index 3436 (Buy-Strategy-Based-on-Close-Price-Breakthrough.md).
    Enter long when ``close > open``; exit at ``entry * (1 + 0.005)`` take-profit
    or when ``close < open`` while holding. Pine ``entry_price`` input stays at
    zero and is unused — port tracks actual fill price. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine sizing.

    Changelog 2026-08-14: initial port; fill-price TP replaces broken Pine entry_price.
    """

    def __init__(self, config: CloseAboveOpenTpLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._entry_price: float | None = None
        self._take_profit_price: float | None = None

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        buy_condition = close > open_px
        is_long = False
        if trade:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if trade and not self._has_pending():
            if is_long and self._take_profit_price is not None and close >= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                self._take_profit_price = None
                is_long = False
            elif is_long and close < open_px:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                self._take_profit_price = None
                is_long = False

            if buy_condition and not is_long:
                self._enter(OrderSide.BUY, close)
                self._entry_price = close
                self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct))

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
        assert self.instrument is not None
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
                strategy_slug="close-above-open-tp-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-above-open-tp-long", instrument_id=str(self.config.instrument_id),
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
        self._entry_price = None
        self._take_profit_price = None

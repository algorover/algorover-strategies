from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy


def buy_condition(
  *,
  position_change: float,
  investment_period: Literal["W", "M"],
) -> bool:
    """Mirror Pine ``buyCondition`` from FMZ index 4383."""
    if investment_period == "W":
        return position_change >= 0.0
    return position_change <= 0.0


def take_profit_hit(close: float, avg_price: float, take_profit_pct: float) -> bool:
    """Return whether the Pine percentage take-profit level was reached."""
    if avg_price <= 0.0:
        return False
    take_profit_level = avg_price * (1.0 + take_profit_pct / 100.0)
    return close >= take_profit_level


class DailyQuoteDcaPctTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.002
    investment_period: Literal["W", "M"] = "W"
    stop_loss_pct: PositiveFloat = 0.2
    take_profit_pct: PositiveFloat = 0.1
    max_pyramiding: PositiveInt = 5
    warmup_days: PositiveInt = 7


class DailyQuoteDcaPctTpLong(Strategy):
    """Daily quote DCA long with percentage take-profit and pyramiding.

    FMZ index 4383 (定投策略带止盈.md). Executable Pine on ``1d`` bars buys
    ``investmentAmount / close`` when ``buyCondition`` holds (weekly mode:
    ``change(position_size) >= 0``), pyramiding up to five layers, and closes
  all long exposure when ``close`` reaches ``avg * (1 + takeProfitPct/100)``.
    V3 activates the configured stop-loss for long positions and prioritizes
    exits over further contributions; the source short-only stop was inert.

    Changelog:
    - 2026-08-19: Match Pine same-bar order (entry before take-profit close_all).
    """

    def __init__(self, config: DailyQuoteDcaPctTpLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_position_qty = 0.0
        self._entry_layers = 0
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        if not trade:
            return

        close = bar.close.as_double()
        position = self._open_position()
        current_qty = self._position_qty(position)
        position_change = current_qty - self._prev_position_qty

        if position is not None:
            avg_price = float(position.avg_px_open)
            stop_hit = avg_price > 0 and close <= avg_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if self._exit_pending or stop_hit or take_profit_hit(close, avg_price, float(self.config.take_profit_pct)):
                self._exit_pending = True
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._prev_position_qty = current_qty
                return
        if self._has_pending():
            self._prev_position_qty = current_qty
            return
        if position is None:
            self._entry_layers = 0
            self._exit_pending = False
        if (buy_condition(position_change=position_change, investment_period=self.config.investment_period)
                and self._entry_layers < int(self.config.max_pyramiding) and close > 0.0):
            if self._submit_buy(close):
                self._entry_layers += 1
        self._prev_position_qty = current_qty

    def _submit_buy(self, price: float) -> bool:
        quantity = self._qty(price)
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

    def _open_position(self) -> Position | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    @staticmethod
    def _position_qty(position: Position | None) -> float:
        if position is None:
            return 0.0
        return float(position.signed_qty)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="daily-quote-dca-pct-tp-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-quote-dca-pct-tp-long", instrument_id=str(self.config.instrument_id),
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
        self._prev_position_qty = 0.0
        self._entry_layers = 0
        self._exit_pending = False

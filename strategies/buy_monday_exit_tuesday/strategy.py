from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import datetime, timezone

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveFloat, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def weekday_signals(ts_event: int) -> tuple[bool, bool]:
    """Return the Monday entry and Tuesday exit signals for a closed daily bar."""
    weekday = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).weekday()
    return weekday == 0, weekday == 1


def bracket_prices(entry_price: float, stop_loss_pct: float, take_profit_pct: float) -> tuple[float, float]:
    """Return stop and limit prices using the Pine percentage-point inputs."""
    return (
        entry_price * (1.0 - stop_loss_pct / 100.0),
        entry_price * (1.0 + take_profit_pct / 100.0),
    )


class BuyMondayExitTuesdayConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    stop_loss_pct: PositiveFloat = 4.0
    take_profit_pct: PositiveFloat = 3.0
    notional_fraction: PositiveFloat = 1.0
    warmup_days: int = 0


class BuyMondayExitTuesday(Strategy):
    """Enter long after Monday's daily bar and exit by Tuesday's daily bar.

    The position also exits when a completed bar reaches the stop-loss or
    take-profit level derived from the average entry price. This ports FMZ
    strategy 427270 without adding trend or volatility filters.
    """

    def __init__(self, config: BuyMondayExitTuesdayConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.warmup_days < 0:
            raise ValueError("warmup_days must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        enter_long, scheduled_exit = weekday_signals(bar.ts_event)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)

        if is_long:
            self._refresh_bracket_from_position()
            stop_touched = self._stop_price > 0.0 and bar.low.as_double() <= self._stop_price
            take_profit_touched = (
                self._take_profit_price > 0.0
                and bar.high.as_double() >= self._take_profit_price
            )
            if stop_touched or take_profit_touched or scheduled_exit:
                self.close_all_positions(instrument_id, reduce_only=True)
                return

        if self._has_pending() or is_long or not enter_long:
            return

        close = bar.close.as_double()
        self._enter(close)
        self._stop_price, self._take_profit_price = bracket_prices(
            close,
            float(self.config.stop_loss_pct),
            float(self.config.take_profit_pct),
        )

    def _refresh_bracket_from_position(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        self._stop_price, self._take_profit_price = bracket_prices(
            float(positions[0].avg_px_open),
            float(self.config.stop_loss_pct),
            float(self.config.take_profit_pct),
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
                strategy_slug="buy-monday-exit-tuesday", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="buy-monday-exit-tuesday", instrument_id=str(self.config.instrument_id),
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
        self._stop_price = 0.0
        self._take_profit_price = 0.0

        return True

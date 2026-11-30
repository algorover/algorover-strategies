from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def short_exit_triggered(
    close: float,
    entry_price: float,
    bar_index: int,
    exit_bar_index: int,
    price_drop_pct: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> bool:
    """Return whether the source close-based short exit condition is met."""
    price_drop = close <= entry_price * (1.0 - price_drop_pct / 100.0)
    stop_loss = close >= entry_price * (1.0 + stop_loss_pct / 100.0)
    take_profit = close <= entry_price * (1.0 - take_profit_pct / 100.0)
    return bar_index >= exit_bar_index or price_drop or stop_loss or take_profit


def short_stop_hit(close: float, entry_price: float | None, stop_loss_pct: float) -> bool:
    """Source close-based short stop, compared scaled by 100; unknown entry fails closed."""
    if entry_price is None or entry_price <= 0.0:
        return True
    return close * 100.0 >= entry_price * (100.0 + stop_loss_pct)


def risk_size_multiplier(risk_per_trade_pct: float, stop_loss_pct: float) -> float:
    """Source risk / stop-distance notional fraction as a multiplier bounded at 1."""
    return min(1.0, float(risk_per_trade_pct) / float(stop_loss_pct))


STRATEGY_SLUG = "dynamic-position-sizing-short-forex"


class DynamicPositionSizingShortForexConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_duration_bars: int = 7
    price_drop_pct: float = 30.0
    risk_per_trade_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: float = 30.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicPositionSizingShortForex(Strategy):
    """Flat-only short strategy with equity-risk position sizing and close exits.

    FMZ 452696 runs on daily bars, enters short whenever no trade is open, and
    stores the signal close as its exit reference. The duration input is named
    in days by the source but is added directly to ``bar_index``; this port
    therefore preserves it as a bar count.

    Managed runtime (Strategy Refactor V3): the source risk sizing (balance x
    risk_per_trade_pct / stop_loss_pct of notional) maps to ``order_fraction`` of
    ``initial_capital`` x ``leverage`` times the bounded ``strategy_size_multiplier``
    min(1, risk_per_trade_pct / stop_loss_pct), through the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot. The source
    close-based ``stop_loss_pct`` stop latches a reduce-only exit (cancel open
    orders, keep closing) until flat with nothing pending; a missing entry
    reference falls back to the actual average fill.
    """

    def __init__(self, config: DynamicPositionSizingShortForexConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.price_drop_pct <= 100.0:
            raise ValueError("price_drop_pct must be between 0 and 100")
        if not 0.1 <= config.risk_per_trade_pct <= 100.0:
            raise ValueError("risk_per_trade_pct must be between 0.1 and 100")
        if config.take_profit_pct < 0.0:
            raise ValueError("take_profit_pct must be non-negative")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_index = -1
        self._entry_price: float | None = None
        self._exit_bar_index: int | None = None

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
        self._bar_index += 1
        instrument_id = self.config.instrument_id
        close = bar.close.as_double()
        is_short = self.portfolio.is_net_short(instrument_id)
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_short and self._stop_required(close)):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if is_short or is_long:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
                self._entry_price = None
                self._exit_bar_index = None
            return
        if self._has_pending():
            return

        if is_short:
            if self._should_exit(close):
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if is_long:
            return

        quantity = self._qty(
            close,
            risk_size_multiplier(self.config.risk_per_trade_pct, self.config.stop_loss_pct),
        )
        if quantity is None:
            return
        self._entry_price = close
        self._exit_bar_index = self._bar_index + self.config.short_duration_bars
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, close: float) -> bool:
        entry = self._entry_price
        if entry is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else None
        return short_stop_hit(close, entry, float(self.config.stop_loss_pct))

    def _should_exit(self, close: float) -> bool:
        if self._entry_price is None or self._exit_bar_index is None:
            return False
        return short_exit_triggered(
            close=close,
            entry_price=self._entry_price,
            bar_index=self._bar_index,
            exit_bar_index=self._exit_bar_index,
            price_drop_pct=float(self.config.price_drop_pct),
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._bar_index = -1
        self._entry_price = None
        self._exit_bar_index = None

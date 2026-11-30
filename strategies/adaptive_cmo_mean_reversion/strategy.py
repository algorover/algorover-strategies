from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


def chande_momentum_oscillator(changes: tuple[float, ...]) -> float | None:
    """Return CMO for a complete change window, or None for a flat window."""
    if not changes:
        raise ValueError("changes must not be empty")
    gains = sum(change for change in changes if change > 0.0)
    losses = sum(-change for change in changes if change < 0.0)
    denominator = gains + losses
    if denominator == 0.0:
        return None
    return 100.0 * (gains - losses) / denominator


def bars_since_condition(previous: int | None, condition: bool) -> int | None:
    """Match Pine barssince behavior for a boolean condition."""
    if condition:
        return 0
    if previous is None:
        return None
    return previous + 1


class AdaptiveCmoMeanReversionConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmo_period: PositiveInt = 9
    buy_threshold: float = -50.0
    sell_threshold: float = 50.0
    max_bars_since_buy: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 14


class AdaptiveCmoMeanReversion(Strategy):
    """Long-only daily CMO mean-reversion strategy from FMZ strategy 474705.

    A long entry occurs below the buy threshold. The position closes above the
    sell threshold or once Pine-style bars-since-buy reaches the configured
    limit. Repeated oversold bars reset that timer, matching the source.
    """

    def __init__(self, config: AdaptiveCmoMeanReversionConfig) -> None:
        super().__init__(config)
        if config.buy_threshold >= config.sell_threshold:
            raise ValueError("buy_threshold must be less than sell_threshold")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.cmo_period) + 1)
        self._bars_since_buy: int | None = None
        self._in_trade = False
        self._entry_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._in_trade = self.portfolio.is_net_long(self.config.instrument_id)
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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        buy, sell = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long):
            return

        if buy and not self._in_trade:
            if self._enter(close):
                self._in_trade = True
        if sell:
            if self._in_trade or self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._in_trade = False
            self._clear_risk_state()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        self._closes.append(bar.close.as_double())
        period = int(self.config.cmo_period)
        if len(self._closes) < period + 1:
            return None

        closes = tuple(self._closes)
        changes = tuple(closes[index] - closes[index - 1] for index in range(1, len(closes)))
        cmo = chande_momentum_oscillator(changes)
        buy = cmo is not None and cmo < self.config.buy_threshold
        self._bars_since_buy = bars_since_condition(self._bars_since_buy, buy)
        timed_exit = (
            self._bars_since_buy is not None
            and self._bars_since_buy >= int(self.config.max_bars_since_buy)
        )
        sell = (cmo is not None and cmo > self.config.sell_threshold) or timed_exit
        if not trade:
            return None
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if not is_long or self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        return close <= self._entry_price * (1.0 - stop_ratio)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool) -> bool:
        if not is_long:
            return False
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._in_trade = False
        self._clear_risk_state()
        return True

    def _enter(self, price: float) -> bool:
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
        self._mark_entry(price)
        return True

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-cmo-mean-reversion",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-cmo-mean-reversion",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._bars_since_buy = None
        self._in_trade = False
        self._clear_risk_state()

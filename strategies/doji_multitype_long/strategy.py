from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "doji-multitype-long"


def _doji_buy_signal(
    open_: float,
    high: float,
    low: float,
    close: float,
    *,
    doji_body_pct: float,
    long_legged_body_pct: float,
) -> bool:
    if close <= 0.0:
        return False
    body_size = abs(close - open_)
    body_pct = body_size / close
    upper_shadow = high - max(open_, close)
    lower_shadow = min(open_, close) - low
    doji = (
        body_pct <= doji_body_pct
        and upper_shadow > body_size * 2.0
        and lower_shadow > body_size * 2.0
    )
    dragonfly = (
        body_pct <= doji_body_pct
        and upper_shadow > body_size * 2.0
        and lower_shadow <= body_size * 0.5
    )
    gravestone = (
        body_pct <= doji_body_pct
        and upper_shadow <= body_size * 0.5
        and lower_shadow > body_size * 2.0
    )
    long_legged = (
        body_pct <= long_legged_body_pct
        and upper_shadow > body_size * 2.0
        and lower_shadow > body_size * 2.0
    )
    return doji or dragonfly or gravestone or long_legged


def _stop_hit(low: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Long stop measured from the actual average fill price, in percent."""
    return low <= average_entry * (1.0 - stop_loss_pct / 100.0)


class DojiMultitypeLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    doji_body_pct: PositiveFloat = 0.0005
    long_legged_body_pct: PositiveFloat = 0.0002
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.47


class DojiMultitypeLong(Strategy):
    """Multi-type doji and hanging-man long entries.

    FMZ index 5621 (阴阳吊颈线策略Yin-Yang-Hanging-Man-Strategy.md). Pine
    doji/dragonfly/gravestone/long-legged patterns on absolute body thresholds;
    defaults use ``body/close`` pct (0.05% / 0.02%) for crypto scale. Long-only
    entry with no Pine exit. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Managed migration adds a percent stop from the actual average fill price
    (``stop_loss_pct``) with an exit latch: cancel open orders and keep closing
    reduce-only until the position is actually flat with no pending orders.
    """

    def __init__(self, config: DojiMultitypeLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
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
        buy = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        if self._exit_pending or (is_long and self._stop_required(bar.low.as_double())):
            self._run_exit_latch(is_long)
            return
        if buy is None or not buy or self._has_pending():
            return
        if not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _average_entry(self) -> float | None:
        positions = [
            position
            for position in self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if float(position.quantity) > 0.0
        ]
        quantity = sum(float(position.quantity) for position in positions)
        if quantity <= 0.0:
            return None
        return sum(
            float(position.avg_px_open) * float(position.quantity) for position in positions
        ) / quantity

    def _stop_required(self, low: float) -> bool:
        average_entry = self._average_entry()
        if average_entry is None:
            return False
        return _stop_hit(low, average_entry, float(self.config.stop_loss_pct))

    def _run_exit_latch(self, is_long: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with nothing pending."""
        iid = self.config.instrument_id
        self._exit_pending = True
        pending = self._has_pending()
        if pending:
            self.cancel_all_orders(iid)
            return
        if is_long:
            self.close_all_positions(iid, reduce_only=True)
            return
        self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        buy = _doji_buy_signal(
            open_,
            high,
            low,
            close,
            doji_body_pct=float(self.config.doji_body_pct),
            long_legged_body_pct=float(self.config.long_legged_body_pct),
        )
        if not trade:
            return False
        return buy

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """The only exposure-increasing path; always sized through ``_qty``."""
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False

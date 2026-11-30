from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class BbUpperBreakMiddleCloseLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbUpperBreakMiddleCloseLong(Strategy):
    """Bollinger upper-band sticky long with middle-band close.

    FMZ index 4484 (布林带突破-Swing-交易策略Bollinger-Bands-Breakout-Swing-Trading-Strategy.md).
    Pine: ``strategy.entry("Buy", long)`` when ``close > upper``; ``strategy.close("Buy")``
    when ``close < basis``. Long-only; bands are SMA ± mult * population stdev of close.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces
    default equity percent sizing.
    """

    def __init__(self, config: BbUpperBreakMiddleCloseLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))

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
        bands = self._advance(bar, trade=True)
        if bands is None:
            return

        basis, upper, _lower = bands
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long:
            average_open_price = self._average_open_price()
            if average_open_price is not None:
                stop_price = average_open_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                if bar.low.as_double() <= stop_price:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    return

        if close > upper and not is_long:
            if not self._has_pending():
                if self._enter(close):
                    is_long = True

        if is_long and close < basis:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        if not trade:
            return None
        return basis, upper, lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        return True

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-upper-break-middle-close-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-break-middle-close-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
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

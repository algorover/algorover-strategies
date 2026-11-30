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


class BbUpperBreakToleranceLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.9
    trend_tolerance: PositiveInt = 4
    warmup_days: PositiveInt = 90


class BbUpperBreakToleranceLong(Strategy):
    """Long-only Bollinger upper-band breakout with hold-tolerance and basis-touch exits.

    FMZ index 4466 (布林带动态突破加速度量化交易策略Bollinger-Bands-Dynamic-Breakout-
    Momentum-Trading-Strategy.md). Pine: long on ``crossover(close, upper)`` when
    flat. While long, reset a counter when ``close > upper``, else increment;
    close when the counter reaches ``trend_tolerance`` or ``low <= basis``.
    Short entry/exit blocks are commented out in source. Overview ADX/ATR
    snippets are not in the executable strategy block. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    2026-08-19: entry before same-bar exit management to match Pine
    ``strategy.entry`` then ``position_size > 0`` block (basis-touch exit on
    breakout bar).
    """

    def __init__(self, config: BbUpperBreakToleranceLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._bars_not_above_upper = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_entry, close, upper, basis, low = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if long_entry and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            is_long = True
            self._bars_not_above_upper = 0

        if is_long:
            if close > upper:
                self._bars_not_above_upper = 0
            else:
                self._bars_not_above_upper += 1
            if (
                self._bars_not_above_upper >= int(self.config.trend_tolerance)
                or low <= basis
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_not_above_upper = 0

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, float, float, float, float] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            self._prev_close = close
            return None
        basis, upper, _ = bands
        long_entry = (
            prior_close is not None
            and prior_upper is not None
            and prior_close <= prior_upper
            and close > upper
        )
        self._prev_close = close
        self._prev_upper = upper
        if not trade:
            return None
        return long_entry, close, upper, basis, low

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-upper-break-tolerance-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-break-tolerance-long",
            instrument_id=str(self.config.instrument_id),
            context={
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
        self._prev_close = None
        self._prev_upper = None
        self._bars_not_above_upper = 0

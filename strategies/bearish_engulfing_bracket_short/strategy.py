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


def bearish_engulfing_signal(
    *,
    prev_open: float,
    prev_close: float,
    open_: float,
    close: float,
    min_body: float,
) -> bool:
    """Match Pine nested engulfing checks on the completed prior bar."""
    prev_body = abs(prev_close - prev_open)
    if prev_body < min_body:
        return False
    if prev_close <= prev_open:
        return False
    if open_ <= close:
        return False
    if open_ < prev_close:
        return False
    if prev_open < close:
        return False
    return (open_ - close) > prev_body


class BearishEngulfingBracketShortConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.0004
    stop_loss_pct: PositiveFloat = 0.0002
    min_body_pct: PositiveFloat = 0.00002
    warmup_days: PositiveInt = 5


class BearishEngulfingBracketShort(Strategy):
    """Short-only bearish engulfing with percent bracket exits from signal close.

    FMZ index 4899 (Bearish-Engulfing-Reversal-Strategy.md). Pine enters short when
    the HPotter bearish engulfing pattern fires; ``posprice`` anchors at signal close;
    take-profit when ``low <= anchor - takeprofit`` and stop when
    ``high >= anchor + stoploss`` (Pine pip defaults 40/20/2 converted to price
    fractions for BTC-scale perps). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-20: reset anchor from engulfing before bracket checks (Pine order).
  Not a near-dupe of ``engulfing_candles`` / ``daily_engulfing_flip``: short-only,
  strict min-body engulfing, bracket from anchor close (not flip).
    """

    def __init__(self, config: BearishEngulfingBracketShortConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._anchor: float = 0.0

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
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close

        signal = False
        if prev_open is not None and prev_close is not None:
            min_body = close * float(self.config.min_body_pct)
            signal = bearish_engulfing_signal(
                prev_open=prev_open,
                prev_close=prev_close,
                open_=open_,
                close=close,
                min_body=min_body,
            )

        if signal:
            self._anchor = close

        if trade and self._anchor > 0.0:
            take_distance = self._anchor * float(self.config.take_profit_pct)
            stop_distance = self._anchor * float(self.config.stop_loss_pct)
            if low <= self._anchor - take_distance or high >= self._anchor + stop_distance:
                self._anchor = 0.0
                if self.portfolio.is_net_short(self.config.instrument_id):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._prev_open = open_
        self._prev_close = close

        if not trade:
            return

        if self._anchor > 0.0:
            if not self.portfolio.is_net_short(self.config.instrument_id) and not self._has_pending():
                self._enter_short(close)
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_short(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.SELL,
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
                strategy_slug="bearish-engulfing-bracket-short",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bearish-engulfing-bracket-short",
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
        self._prev_open = None
        self._prev_close = None
        self._anchor = 0.0

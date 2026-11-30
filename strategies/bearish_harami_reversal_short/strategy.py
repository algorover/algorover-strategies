from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Candle:
    open: float
    high: float
    low: float
    close: float


class BearishHaramiReversalShortConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.029
    stop_loss_pct: PositiveFloat = 0.014
    min_body_pct: PositiveFloat = 0.004
    warmup_days: PositiveInt = 2


def is_bearish_harami(previous: Candle, current: Candle, min_body_pct: float) -> bool:
    min_body = current.close * min_body_pct / 100.0
    return (
        abs(current.close - current.open) >= min_body
        and previous.close > previous.open
        and current.open > current.close
        and current.open <= previous.close
        and previous.open <= current.close
        and (current.open - current.close) < (previous.close - previous.open)
    )


def exit_reason(
    candle: Candle,
    reference_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> str | None:
    take_profit_level = reference_price * (1.0 - take_profit_pct / 100.0)
    stop_loss_level = reference_price * (1.0 + stop_loss_pct / 100.0)
    if candle.low <= take_profit_level:
        return "take_profit"
    if candle.high >= stop_loss_level:
        return "stop_loss"
    return None


class BearishHaramiReversalShort(Strategy):
    """Short-only bearish Harami reversal with percent bracket exits.

    FMZ index 4897 (Bearish-Harami-Reversal-Backtest-Strategy.md). Two-candle bearish
    Harami pattern opens short at signal close; take-profit when low <= ref * (1 - tp_pct),
    stop when high >= ref * (1 + sl_pct). Pine pip literals 20/10/3 converted to ~0.029% /
    0.014% / 0.004% at BTC scale. Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-20: point-based TP/SL/min-body converted to entry-price percentages.
    """

    def __init__(self, config: BearishHaramiReversalShortConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._previous_candle: Candle | None = None
        self._reference_price: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    @staticmethod
    def _to_candle(bar: Bar) -> Candle:
        return Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._previous_candle = self._to_candle(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        current = self._to_candle(bar)
        previous = self._previous_candle
        self._previous_candle = current

        if self._reference_price is not None:
            reason = exit_reason(
                current,
                self._reference_price,
                float(self.config.stop_loss_pct),
                float(self.config.take_profit_pct),
            )
            if reason is not None and not self._exit_pending:
                self._close_position(reason)
            elif self._exit_pending and self._has_no_position_or_orders():
                self._clear_position_state()
            return

        if previous is None or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if not is_bearish_harami(previous, current, float(self.config.min_body_pct)):
            return

        self._enter_short(current.close)

    def _enter_short(self, reference_price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self._reference_price = reference_price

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
                strategy_slug="bearish-harami-reversal-short",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bearish-harami-reversal-short",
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

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing bearish Harami position: {reason}")
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._exit_pending = True

    def _has_no_position_or_orders(self) -> bool:
        return (
            self.portfolio.is_flat(self.config.instrument_id)
            and not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_position_state(self) -> None:
        self._reference_price = None
        self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._previous_candle = None
        self._clear_position_state()

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


class DispEmaEnvelopeStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 9
    percent_above: PositiveFloat = 0.5
    percent_below: PositiveFloat = 0.5
    displacement: PositiveInt = 13
    trade_reverse: bool = False
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.67
    max_hold_bars: PositiveInt = 1440
    warmup_days: PositiveInt = 30


class DispEmaEnvelopeStanceFlip(Strategy):
    """Displaced EMA envelope sticky stance long/short flip.

    FMZ index 5015 (Moving-Average-Displaced-Envelope-Strategy.md). Sticky ``pos``
    from close vs displaced EMA envelope bands: below lower → long, above upper
    → short; ``trade_reverse`` flips ``possig``. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: DispEmaEnvelopeStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._ema_history: deque[float] = deque(maxlen=int(config.displacement) + 2)
        self._pos = 0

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
        possig = self._advance(bar, trade=True)
        flat = self.portfolio.is_flat(self.config.instrument_id)
        self._held_bars = 0 if flat else self._held_bars + 1
        if self._exit_pending or self._held_bars >= self.config.max_hold_bars:
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if not flat:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if possig is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if possig == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if possig == 1:
            if self.config.allow_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not self.portfolio.is_net_long(self.config.instrument_id):
                    self._enter(OrderSide.BUY, close)
            elif is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if possig == -1:
            if self.config.allow_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not self.portfolio.is_net_short(self.config.instrument_id):
                    self._enter(OrderSide.SELL, close)
            elif is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        prev_pos = self._pos

        self._ema.update_raw(close)
        if not self._ema.initialized:
            return None

        ema_val = float(self._ema.value)
        self._ema_history.append(ema_val)
        disp = int(self.config.displacement)
        if len(self._ema_history) <= disp:
            return None

        displaced = self._ema_history[-disp - 1]
        top = displaced * (100.0 + float(self.config.percent_above)) / 100.0
        bottom = displaced * (100.0 - float(self.config.percent_below)) / 100.0

        if close < bottom:
            self._pos = 1
        elif close > top:
            self._pos = -1
        else:
            self._pos = prev_pos

        if not trade:
            return None

        possig = self._pos
        if self.config.trade_reverse:
            if possig == -1:
                possig = 1
            elif possig == 1:
                possig = -1
        return possig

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
                strategy_slug="disp-ema-envelope-stance-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="disp-ema-envelope-stance-flip", instrument_id=str(self.config.instrument_id),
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
        self._held_bars = 0
        self._exit_pending = False
        self._ema.reset()
        self._ema_history.clear()
        self._pos = 0

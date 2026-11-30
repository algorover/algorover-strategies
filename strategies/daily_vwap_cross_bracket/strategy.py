from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import VolumeWeightedAveragePrice
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class DailyVwapCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.3
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    warmup_days: PositiveInt = 5


class DailyVwapCrossBracket(Strategy):
    """Daily session VWAP cross with dynamic stop and percent take-profit.

    FMZ index 2939 Pine uses ``request.security(..., "1D", ta.vwap(close))`` for
    entries on close crossovers/crossunders. Stop is prior bar extreme when it
    lies on the protective side of VWAP, otherwise VWAP itself. Pine ``close±3``
    point targets become ``take_profit_pct`` of entry for crypto perps.
    ``order_fraction`` replaces percent-of-equity qty. Session VWAP on the
    signal timeframe approximates the HTF ``request.security`` feed.

    2026-08-12: Feed VWAP with close*volume (Pine ``ta.vwap(close)``), not the
    Nautilus ``handle_bar`` HLC3 default.
    """

    def __init__(self, config: DailyVwapCrossBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.001 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.vwap = VolumeWeightedAveragePrice()
        self._session_date: date | None = None
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_vwap: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._update_vwap(data)
            self._stash_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        prev_close = self._prev_close
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_vwap = self._prev_vwap

        self._update_vwap(bar)
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        vwap = self.vwap.value if self.vwap.initialized and self.vwap.value > 0.0 else None

        self._stash_bar(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long or is_short:
            stop_hit = low <= self._stop_price if is_long else high >= self._stop_price
            tp_hit = high >= self._take_profit_price if is_long else low <= self._take_profit_price
            if self._exit_pending or stop_hit or tp_hit or min(self._stop_price, self._take_profit_price) <= 0:
                self._exit_pending = True
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if vwap is None or prev_close is None or prev_vwap is None:
            return
        enter_long = prev_close <= prev_vwap and close > vwap
        enter_short = prev_close >= prev_vwap and close < vwap
        if is_long or is_short:
            if (is_long and enter_short) or (is_short and enter_long):
                self._exit_pending = True
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._exit_pending = False
        self._stop_price = self._take_profit_price = 0.0
        if enter_long:
            stop = prev_low if prev_low is not None and prev_low > vwap else vwap
            if 0 < stop < close:
                self._enter(OrderSide.BUY, close, stop)
        elif enter_short:
            stop = prev_high if prev_high is not None and prev_high < vwap else vwap
            if stop > close > 0:
                self._enter(OrderSide.SELL, close, stop)

    def _update_vwap(self, bar: Bar) -> None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self.vwap.reset()
            self._session_date = bar_date
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        self.vwap.update_raw(bar.close.as_double(), bar.volume.as_double(), ts)

    def _stash_bar(self, bar: Bar) -> None:
        self._prev_close = bar.close.as_double()
        self._prev_low = bar.low.as_double()
        self._prev_high = bar.high.as_double()
        self._prev_vwap = self.vwap.value if self.vwap.initialized else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._stop_price = stop
            direction = 1 if side == OrderSide.BUY else -1
            self._take_profit_price = price * (1.0 + direction * float(self.config.take_profit_pct) / 100.0)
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
                strategy_slug="daily-vwap-cross-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-vwap-cross-bracket", instrument_id=str(self.config.instrument_id),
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
        self.vwap.reset()
        self._session_date = None
        self._prev_close = self._prev_low = self._prev_high = self._prev_vwap = None
        self._stop_price = self._take_profit_price = 0.0

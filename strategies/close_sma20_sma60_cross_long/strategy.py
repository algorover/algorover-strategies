from __future__ import annotations

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class CloseSma20Sma60CrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 20
    slow_ma_length: PositiveInt = 60
    warmup_days: PositiveInt = 90


class CloseSma20Sma60CrossLong(Strategy):
    """Close crossing SMA20 and SMA60 with independent long legs — long only.

    FMZ index 5082 (Moving-Average-Crossover-Strategy.md). Pine uses separate
    ``open long20`` / ``open long60`` IDs; each leg sizes
    ``notional_fraction / 2`` with partial add/reduce per leg. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Review 2026-08-20: per-leg partial close/add.
    """

    def __init__(self, config: CloseSma20Sma60CrossLongConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma20 = SimpleMovingAverage(int(config.fast_ma_length))
        self._sma60 = SimpleMovingAverage(int(config.slow_ma_length))
        self._prev_close: float | None = None
        self._prev_sma20: float | None = None
        self._prev_sma60: float | None = None
        self._leg20_active = False
        self._leg60_active = False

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
        if signals is None or self._has_pending():
            return

        enter20, exit20, enter60, exit60 = signals
        close = bar.close.as_double()

        if exit20 and self._leg20_active:
            self._leg20_active = False
            self._exit_leg(close)
        if exit60 and self._leg60_active:
            self._leg60_active = False
            self._exit_leg(close)

        if enter20 and not self._leg20_active:
            self._leg20_active = True
            self._enter_leg(close)
        if enter60 and not self._leg60_active:
            self._leg60_active = True
            self._enter_leg(close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._sma20.update_raw(close)
        self._sma60.update_raw(close)
        if not self._sma20.initialized or not self._sma60.initialized:
            return None

        sma20 = self._sma20.value
        sma60 = self._sma60.value
        enter20 = enter60 = exit20 = exit60 = False
        if trade and self._prev_close is not None and self._prev_sma20 is not None and self._prev_sma60 is not None:
            enter20 = _crossed_over(self._prev_close, self._prev_sma20, close, sma20)
            exit20 = _crossed_under(self._prev_close, self._prev_sma20, close, sma20)
            enter60 = _crossed_over(self._prev_close, self._prev_sma60, close, sma60)
            exit60 = _crossed_under(self._prev_close, self._prev_sma60, close, sma60)

        self._prev_close = close
        self._prev_sma20 = sma20
        self._prev_sma60 = sma60
        if not trade:
            return None
        return enter20, exit20, enter60, exit60

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _leg_qty(self, price: float):
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction / 2.0,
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
                strategy_slug="close-sma20-sma60-cross-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-sma20-sma60-cross-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _enter_leg(self, price: float) -> None:
        quantity = self._leg_qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _exit_leg(self, price: float) -> None:
        quantity = self._leg_qty(price)
        if quantity is None or not self.portfolio.is_net_long(self.config.instrument_id):
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        reduce_qty = min(float(positions[0].quantity), quantity.as_double())
        try:
            qty = self.instrument.make_qty(reduce_qty, round_down=True)
        except ValueError:
            return
        if qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma20.reset()
        self._sma60.reset()
        self._prev_close = None
        self._prev_sma20 = None
        self._prev_sma60 = None
        self._leg20_active = False
        self._leg60_active = False

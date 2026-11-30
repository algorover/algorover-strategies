from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DailyMaObvTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    wma_mid: PositiveInt = 20
    wma_slow: PositiveInt = 200
    obv_ema_length: PositiveInt = 13
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 250


class DailyMaObvTrendLong(Strategy):
    """Daily EMA/WMA stack plus OBV EMA confirmation long-only trend hold.

    FMZ index 3813 (Multi-Period-Trend-Following-with-Volume-Confirmation-Strategy.md).
    Executable Pine: daily EMA9/WMA20/WMA200 all rising and EMA(OBV,13) > OBV opens long;
    closes when either condition fails. Source ``period: 5d`` unsupported on Binance →
    ``1-DAY-LAST-EXTERNAL`` (daily ``request.security`` semantics on daily bars).
    Managed capital fractions replace Pine percent-of-equity default quantity.
    """

    def __init__(self, config: DailyMaObvTrendLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema9 = ExponentialMovingAverage(int(config.ema_fast))
        self._wma20 = WeightedMovingAverage(int(config.wma_mid))
        self._wma200 = WeightedMovingAverage(int(config.wma_slow))
        self._obv_ema = ExponentialMovingAverage(int(config.obv_ema_length))
        self._obv = 0.0
        self._prev_close: float | None = None
        self._prev_ema9: float | None = None
        self._prev_wma20: float | None = None
        self._prev_wma200: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_condition = self._advance(bar, trade=True)
        if buy_condition is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if buy_condition and not is_long:
            self._enter(OrderSide.BUY, close)
        elif not buy_condition and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            if close > prev_close:
                self._obv += volume
            elif close < prev_close:
                self._obv -= volume
        self._obv_ema.update_raw(self._obv)
        self._ema9.update_raw(close)
        self._wma20.update_raw(close)
        self._wma200.update_raw(close)

        buy_condition = False
        if (
            trade
            and self._ema9.initialized
            and self._wma20.initialized
            and self._wma200.initialized
            and self._obv_ema.initialized
            and self._prev_ema9 is not None
            and self._prev_wma20 is not None
            and self._prev_wma200 is not None
        ):
            ema9 = float(self._ema9.value)
            wma20 = float(self._wma20.value)
            wma200 = float(self._wma200.value)
            trend_condition = (
                ema9 > self._prev_ema9
                and wma20 > self._prev_wma20
                and wma200 > self._prev_wma200
            )
            obv_condition = float(self._obv_ema.value) > self._obv
            buy_condition = trend_condition and obv_condition

        if self._ema9.initialized:
            self._prev_ema9 = float(self._ema9.value)
        if self._wma20.initialized:
            self._prev_wma20 = float(self._wma20.value)
        if self._wma200.initialized:
            self._prev_wma200 = float(self._wma200.value)
        self._prev_close = close
        if not trade:
            return None
        return buy_condition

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
                strategy_slug="daily-ma-obv-trend-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-ma-obv-trend-long", instrument_id=str(self.config.instrument_id),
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
        self._ema9.reset()
        self._wma20.reset()
        self._wma200.reset()
        self._obv_ema.reset()
        self._obv = 0.0
        self._prev_close = None
        self._prev_ema9 = None
        self._prev_wma20 = None
        self._prev_wma200 = None

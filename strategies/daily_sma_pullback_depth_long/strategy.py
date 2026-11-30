from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DailySmaPullbackDepthLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length_1: PositiveInt = 200
    ma_length_2: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 0.07
    too_deep_pct: PositiveFloat = 0.27
    too_thin_pct: PositiveFloat = 0.03
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.32
    warmup_days: PositiveInt = 220


class DailySmaPullbackDepthLong(Strategy):
    """Dual-SMA uptrend pullback long with depth filters and percent stop.

    FMZ index 4074 (Multi-Timeframe-Bitcoin-Binance-Coin-and-Ethereum-Pullback-Trading-Strategy.md).
    Executable Pine: long when ``close>ma1`` and ``close<ma2`` with ``too_deep``/``too_thin`` on
    ``ma2/ma1-1``; exit when ``close>ma2`` and ``close<low[1]`` or drawdown stop from ``buy_price``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (``basePeriod: 1h`` narrative only).
    """

    def __init__(self, config: DailySmaPullbackDepthLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma1 = SimpleMovingAverage(int(config.ma_length_1))
        self._ma2 = SimpleMovingAverage(int(config.ma_length_2))
        self._prev_low: float | None = None
        self._prev_buy_signal = False
        self._buy_price: float | None = None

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
        state = self._advance(bar, trade=True)

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)

        if is_long and (self._exit_pending or (state is not None and state["exit"])):
            self.close_all_positions(trade_id, reduce_only=True)
            self._exit_pending = True
            return

        if self._has_pending():
            return

        if not is_long:
            self._exit_pending = False
            if state is not None and state["buy"]:
                self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        self._ma1.update_raw(close)
        self._ma2.update_raw(close)
        if not self._ma1.initialized or not self._ma2.initialized or self._prev_low is None:
            self._prev_low = low
            return None

        ma1 = float(self._ma1.value)
        ma2 = float(self._ma2.value)
        ratio = (ma2 / ma1 - 1.0) if ma1 != 0.0 else 0.0
        too_deep_ok = ratio < float(self.config.too_deep_pct)
        too_thin_ok = ratio > float(self.config.too_thin_pct)
        is_long = self.portfolio.is_net_long(self.config.instrument_id) if trade else False
        buy = (
            close > ma1
            and close < ma2
            and too_deep_ok
            and too_thin_ok
            and not is_long
        )

        if self._prev_buy_signal:
            self._buy_price = open_

        exit_signal = False
        if is_long:
            exit_ma = close > ma2 and close < self._prev_low
            stop_hit = False
            if self._buy_price is not None and close != 0.0:
                stop_distance = (self._buy_price - close) / close
                stop_hit = stop_distance > float(self.config.stop_loss_pct)
            exit_signal = exit_ma or stop_hit

        self._prev_buy_signal = buy
        self._prev_low = low
        return {"buy": buy, "exit": exit_signal}

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
                strategy_slug="daily-sma-pullback-depth-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-sma-pullback-depth-long", instrument_id=str(self.config.instrument_id),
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
        self._ma1.reset()
        self._ma2.reset()
        self._prev_low = None
        self._prev_buy_signal = False
        self._buy_price = None

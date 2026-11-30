from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BullMarketSupportBandLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    sma_length: PositiveInt = 20
    ema_length: PositiveInt = 21
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 180


class BullMarketSupportBandLong(Strategy):
    """Weekly 20 SMA x 21 EMA bull market support band — long only.

    FMZ index 3983 (Multi-Indicator-Trend-Crossing-Strategy-Bull-Market-Support-Band-
    Trading-System.md). Pine computes SMA20 and EMA21 on daily close then
    ``request.security(..., 'W', ...)``; native ``1-DAY`` + ``1-WEEK`` bars replace
    security. Long on weekly SMA cross above EMA; close on cross below. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-18: weekly series snapshots daily SMA/EMA (not weekly-close MAs).
    """

    def __init__(self, config: BullMarketSupportBandLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._daily_sma = SimpleMovingAverage(int(config.sma_length))
        self._daily_ema = ExponentialMovingAverage(int(config.ema_length))
        self._out_sma = 0.0
        self._out_ema = 0.0
        self._prev_sma = 0.0
        self._prev_ema = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._snapshot_weekly()
        elif data.bar_type == self.signal_bar_type:
            self._warmup_daily(data)
            self._advance_daily(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._snapshot_weekly()
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._warmup_daily(bar)
        self._advance_daily(bar, trade=True)

    def _warmup_daily(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._daily_sma.update_raw(close)
        self._daily_ema.update_raw(close)

    def _snapshot_weekly(self) -> None:
        if self._daily_sma.initialized and self._daily_ema.initialized:
            self._out_sma = float(self._daily_sma.value)
            self._out_ema = float(self._daily_ema.value)

    def _advance_daily(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        if self._out_sma <= 0.0 or self._out_ema <= 0.0:
            return None
        sma_val = self._out_sma
        ema_val = self._out_ema
        cross_up = _crossed_over(self._prev_sma, self._prev_ema, sma_val, ema_val)
        cross_down = _crossed_under(self._prev_sma, self._prev_ema, sma_val, ema_val)
        self._prev_sma, self._prev_ema = sma_val, ema_val
        if not trade:
            return cross_up, cross_down

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        if cross_up and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
        elif cross_down and is_long and not self._has_pending():
            self.close_all_positions(trade_id, reduce_only=True)
        return cross_up, cross_down

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
                strategy_slug="bull-market-support-band-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bull-market-support-band-long", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._daily_sma.reset()
        self._daily_ema.reset()
        self._out_sma = 0.0
        self._out_ema = 0.0
        self._prev_sma = 0.0
        self._prev_ema = 0.0

        return True

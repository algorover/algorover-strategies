from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def ohlc4(bar: Bar) -> float:
    return (
        bar.open.as_double()
        + bar.high.as_double()
        + bar.low.as_double()
        + bar.close.as_double()
    ) / 4.0


class CdcActionZoneGreenLongCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    ap_period: PositiveInt = 2
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    warmup_days: PositiveInt = 60


class CdcActionZoneGreenLongClose(Strategy):
    """CDC Action Zone green/red zone long-only entries and closes.

    FMZ index 5097 (Crossover-Master-Reversal-Breakout-Strategy.md). AP=EMA(ohlc4,2),
    Fast=EMA(AP,12), Slow=EMA(AP,26). Green zone is Fast>Slow with AP>Fast; Red is
    Fast<Slow with AP<Fast. Buy on first Green bar; ``strategy.close_all`` on first
    Red bar (long-only, no short leg). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: CdcActionZoneGreenLongCloseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ap: float | None = None
        self._fast: float | None = None
        self._slow: float | None = None
        self._prev_green = False
        self._prev_red = False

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
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        buy = state["green"] and not self._prev_green
        sell = state["red"] and not self._prev_red
        self._prev_green = state["green"]
        self._prev_red = state["red"]
        if not buy and not sell:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        src = ohlc4(bar)
        self._ap = ema_next(self._ap, src, int(self.config.ap_period))
        if self._ap is None:
            return None
        self._fast = ema_next(self._fast, self._ap, int(self.config.fast_period))
        self._slow = ema_next(self._slow, self._ap, int(self.config.slow_period))
        if self._fast is None or self._slow is None:
            return None
        bullish = self._fast > self._slow
        bearish = self._fast < self._slow
        green = bullish and self._ap > self._fast
        red = bearish and self._ap < self._fast
        if not trade:
            self._prev_green = green
            self._prev_red = red
        return {"green": green, "red": red}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
        if price <= 0.0:
            return None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cdc-action-zone-green-long-close", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cdc-action-zone-green-long-close", instrument_id=str(self.config.instrument_id),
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
        self._ap = None
        self._fast = None
        self._slow = None
        self._prev_green = False
        self._prev_red = False

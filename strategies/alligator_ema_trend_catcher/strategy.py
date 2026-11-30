from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineSmma:
    """Track Pine SMMA values using an SMA seed followed by recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, source: float) -> float | None:
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + source) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class AlligatorEmaTrendCatcherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    jaw_length: PositiveInt = 8
    teeth_length: PositiveInt = 5
    lips_length: PositiveInt = 3
    trendline_length: PositiveInt = 200
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30


class AlligatorEmaTrendCatcher(Strategy):
    """SMMA Alligator alignment with EMA trendline entry/exit.

    FMZ index 4368 (威廉鳄鱼均线趋势捕捉策略-William-Alligator-Moving-Average-Trend-Catcher-Strategy.md).
    Long when close above EMA(200) and lips>teeth>jaw while flat; exit long on close below
    EMA with bearish stack. Mirror for shorts. Plot offsets omitted. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: AlligatorEmaTrendCatcherConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._jaw = PineSmma(int(config.jaw_length))
        self._teeth = PineSmma(int(config.teeth_length))
        self._lips = PineSmma(int(config.lips_length))
        self._trendline = ExponentialMovingAverage(int(config.trendline_length))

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_flat = not is_long and not is_short

        if is_long and state["exit_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            is_flat = True
        elif is_short and state["exit_short"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            is_flat = True

        if is_flat and state["enter_long"] and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif is_flat and state["enter_short"] and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        close = bar.close.as_double()
        jaw = self._jaw.update(hl2)
        teeth = self._teeth.update(hl2)
        lips = self._lips.update(hl2)
        self._trendline.update_raw(close)

        if jaw is None or teeth is None or lips is None or not self._trendline.initialized:
            return None

        trend = float(self._trendline.value)
        bullish = lips > teeth and teeth > jaw
        bearish = lips < teeth and teeth < jaw

        state = {
            "enter_long": close > trend and bullish,
            "enter_short": close < trend and bearish,
            "exit_long": close < trend and bearish,
            "exit_short": close > trend and bullish,
        }
        return state if trade else None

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
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="alligator_ema_trend_catcher", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="alligator_ema_trend_catcher", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._jaw.reset()
        self._teeth.reset()
        self._lips.reset()
        self._trendline.reset()

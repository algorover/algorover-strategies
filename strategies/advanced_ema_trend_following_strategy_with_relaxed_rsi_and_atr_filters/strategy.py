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


def evaluate_signal(
    *,
    previous_short_ema: float,
    previous_long_ema: float,
    short_ema: float,
    long_ema: float,
    trend_ema: float,
    close: float,
) -> tuple[bool, bool, bool, bool]:
    """Return buy, sell, close-long, and close-short signals in that order."""
    crossed_up = short_ema > long_ema and previous_short_ema <= previous_long_ema
    crossed_down = short_ema < long_ema and previous_short_ema >= previous_long_ema
    buy_signal = crossed_up and close > trend_ema
    sell_signal = crossed_down and close < trend_ema
    return buy_signal, sell_signal, crossed_down, crossed_up


class AdvancedEmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 20
    long_ema_length: PositiveInt = 50
    trend_ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 10


class AdvancedEmaTrendFollowing(Strategy):
    """Trade EMA crossovers only when the close agrees with the trend EMA.

    The source declares RSI and ATR inputs and plots their values, but neither
    indicator participates in its entry or exit expressions. Their numeric
    inputs remain in the config without adding filters that the source lacks.
    Opposite EMA crossovers close positions even when the trend filter blocks
    a new position in the other direction.
    """

    def __init__(self, config: AdvancedEmaTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_length))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_length))
        self._trend_ema = ExponentialMovingAverage(int(config.trend_ema_length))
        self._previous_short_ema: float | None = None
        self._previous_long_ema: float | None = None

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

        buy_signal, sell_signal, close_long, close_short = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if buy_signal and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell_signal and not is_short:
            self._enter(OrderSide.SELL, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        self._trend_ema.update_raw(close)

        indicators_ready = (
            self._short_ema.initialized
            and self._long_ema.initialized
            and self._trend_ema.initialized
        )
        signals = None
        if (
            trade
            and indicators_ready
            and self._previous_short_ema is not None
            and self._previous_long_ema is not None
        ):
            signals = evaluate_signal(
                previous_short_ema=self._previous_short_ema,
                previous_long_ema=self._previous_long_ema,
                short_ema=float(self._short_ema.value),
                long_ema=float(self._long_ema.value),
                trend_ema=float(self._trend_ema.value),
                close=close,
            )

        if indicators_ready:
            self._previous_short_ema = float(self._short_ema.value)
            self._previous_long_ema = float(self._long_ema.value)
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="advanced-ema-trend-following-strategy-with-relaxed-rsi-and-atr-filters", error=exc, instrument_id=str(self.config.instrument_id))
            return False
        emit_order_sizing_approved(strategy_slug="advanced-ema-trend-following-strategy-with-relaxed-rsi-and-atr-filters", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._trend_ema.reset()
        self._previous_short_ema = None
        self._previous_long_ema = None

from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def update_trailing_stop(
    *,
    source: float,
    previous_source: float | None,
    previous_stop: float | None,
    loss: float,
) -> float:
    """Return the next ATR trailing stop from the source recurrence."""
    if previous_stop is None or previous_source is None:
        return source + loss
    if source > previous_stop and previous_source > previous_stop:
        return max(previous_stop, source - loss)
    if source < previous_stop and previous_source < previous_stop:
        return min(previous_stop, source + loss)
    return source - loss if source > previous_stop else source + loss


def crossover_signal(
    *,
    source: float,
    previous_source: float | None,
    stop: float,
    previous_stop: float | None,
) -> tuple[bool, bool]:
    """Return ``(buy, sell)`` for the EMA(1) and trailing-stop cross."""
    if previous_source is None or previous_stop is None:
        return False, False
    buy = previous_source <= previous_stop and source > stop
    sell = previous_source >= previous_stop and source < stop
    return buy, sell


class AtrDynamicTrendEmaConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ ATR dynamic trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sensitivity: PositiveFloat = 1.0
    atr_period: PositiveInt = 10
    use_hlc3: bool = False
    warmup_days: PositiveInt = 14


class AtrDynamicTrendEma(Strategy):
    """Reverse between long and short positions on ATR stop crossovers.

    EMA(1) is exactly the selected bar source, so the crossover is evaluated
    directly against the recursive ATR trailing stop. The optional source
    matches the FMZ expression: regular HLC3 rather than synthetic candles.
    No separate stop-loss or take-profit order exists in the source strategy.
    """

    def __init__(self, config: AtrDynamicTrendEmaConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period)
        self._previous_source: float | None = None
        self._trailing_stop: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell = self._update(bar)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
        elif sell and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update ATR state and return the current ``(buy, sell)`` signal."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        source = (high + low + close) / 3.0 if self.config.use_hlc3 else close
        self.atr.update_raw(high, low, close)
        if not self.atr.initialized:
            return False, False

        previous_stop = self._trailing_stop
        stop = update_trailing_stop(
            source=source,
            previous_source=self._previous_source,
            previous_stop=previous_stop,
            loss=float(self.config.sensitivity) * self.atr.value,
        )
        signal = crossover_signal(
            source=source,
            previous_source=self._previous_source,
            stop=stop,
            previous_stop=previous_stop,
        )
        self._previous_source = source
        self._trailing_stop = stop
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            price = float(self.cache.quote_tick(self.config.instrument_id).ask_price if side == OrderSide.BUY else self.cache.quote_tick(self.config.instrument_id).bid_price)
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except (OrderSizingError, ValueError, AttributeError) as exc:
            if isinstance(exc, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug="atr-dynamic-trend-ema", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="atr-dynamic-trend-ema", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double()})
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._previous_source = None
        self._trailing_stop = None

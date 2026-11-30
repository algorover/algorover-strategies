from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class BarDecision:
    """Signals produced after one completed source bar."""

    buy: bool = False
    sell: bool = False
    exit_long: bool = False
    exit_short: bool = False


def evaluate_bar_decision(
    *,
    low: float,
    high: float,
    close: float,
    volume: float,
    signal_line: float | None,
    average_volume: float | None,
    previous_low: float | None,
    previous_high: float | None,
    previous_signal_line: float | None,
    volume_multiplier: float,
) -> BarDecision:
    """Return entry and exit signals using Pine crossover semantics.

    Entry signals require both the current and previous signal lines. Exit
    signals only require the prior bar extremes and are independent of entry
    indicator warm-up. Position state is applied by the strategy caller.
    """
    buy = False
    sell = False
    if (
        signal_line is not None
        and average_volume is not None
        and previous_signal_line is not None
    ):
        volume_confirmed = volume > average_volume * volume_multiplier
        buy = volume_confirmed and low > signal_line and previous_low is not None and (
            previous_low <= previous_signal_line
        )
        sell = volume_confirmed and high < signal_line and previous_high is not None and (
            previous_high >= previous_signal_line
        )

    return BarDecision(
        buy=buy,
        sell=sell,
        exit_long=previous_low is not None and close < previous_low,
        exit_short=previous_high is not None and close > previous_high,
    )


class AtrVolumeDynamicSignalConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ ATR and volume signal-line strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 50
    atr_length: PositiveInt = 20
    signal_line_offset: int = 1
    volume_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 7


class AtrVolumeDynamicSignal(Strategy):
    """Trade signal-line crosses confirmed by relative bar volume.

    The source uses completed one-hour bars. Long entries occur when bar low
    crosses above SMA(close) minus ATR times the offset; short entries use the
    symmetric high cross below the same line. Existing positions close when
    close crosses the prior bar extreme. The source has no fixed stop-loss or
    take-profit order.
    """

    def __init__(self, config: AtrVolumeDynamicSignalConfig) -> None:
        super().__init__(config)
        if config.signal_line_offset < 0:
            raise ValueError("signal_line_offset must be non-negative")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_length)
        self._closes: deque[float] = deque(maxlen=config.sma_length)
        self._volumes: deque[float] = deque(maxlen=config.sma_length)
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._previous_signal_line: float | None = None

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
        decision = self._update(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        should_close = (is_long and decision.exit_long) or (is_short and decision.exit_short)
        if should_close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        if decision.buy and not is_long:
            if is_short and not should_close:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif decision.sell and not is_short:
            if is_long and not should_close:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update(self, bar: Bar) -> BarDecision:
        """Update indicator state and return signals for the completed bar."""
        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self.atr.update_raw(high, low, close)
        self._closes.append(close)
        self._volumes.append(volume)

        signal_line: float | None = None
        average_volume: float | None = None
        if len(self._closes) == self.config.sma_length and self.atr.initialized:
            average_close = sum(self._closes) / self.config.sma_length
            average_volume = sum(self._volumes) / self.config.sma_length
            signal_line = average_close - self.atr.value * self.config.signal_line_offset

        decision = evaluate_bar_decision(
            low=low,
            high=high,
            close=close,
            volume=volume,
            signal_line=signal_line,
            average_volume=average_volume,
            previous_low=self._previous_low,
            previous_high=self._previous_high,
            previous_signal_line=self._previous_signal_line,
            volume_multiplier=float(self.config.volume_multiplier),
        )
        self._previous_low = low
        self._previous_high = high
        self._previous_signal_line = signal_line
        return decision

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-volume-dynamic-signal",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-volume-dynamic-signal",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._closes.clear()
        self._volumes.clear()
        self._previous_low = None
        self._previous_high = None
        self._previous_signal_line = None

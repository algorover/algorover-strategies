from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BugraDualKineticMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 5
    percent: float = 1.0
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 5


class BugraDualKineticMovingAverageStrategy(Strategy):
    """Trade the long-only VAR and OTT crossover from FMZ strategy 442114.

    The Pine source enters long when the close crosses above OTT and closes that
    long when the close crosses below OTT. Its Wavetrend and date inputs do not
    affect the executable signal path, so they are intentionally not modeled.
    """

    def __init__(self, config: BugraDualKineticMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if config.percent < 0.0:
            raise ValueError("percent must be greater than or equal to zero")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._gains: deque[float] = deque(maxlen=int(config.period))
        self._losses: deque[float] = deque(maxlen=int(config.period))
        self._previous_close: float | None = None
        self._var_value = 0.0
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1
        self._previous_ott: float | None = None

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
            self._advance_close(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        if self._loss_stop_hit(bar.close.as_double()):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        long_signal, close_signal = self._advance_close(
            bar.close.as_double(),
            trade=True,
        )
        if self._has_pending():
            return
        if close_signal and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_signal and not self.portfolio.is_net_long(self.config.instrument_id):
            quantity = self._quantity(bar.close.as_double())
            if quantity is not None:
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.BUY,
                        quantity=quantity,
                    ),
                )

    def _advance_close(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        """Advance the Pine state and return ``(enter_long, close_long)``."""
        change = 0.0 if self._previous_close is None else close - self._previous_close
        self._gains.append(max(change, 0.0))
        self._losses.append(max(-change, 0.0))
        gain_sum = sum(self._gains)
        loss_sum = sum(self._losses)
        denominator = gain_sum + loss_sum
        if denominator == 0.0:
            self._var_value = 0.0
        else:
            cmo = (gain_sum - loss_sum) / denominator
            alpha = 2.0 / (int(self.config.period) + 1.0)
            weight = alpha * abs(cmo)
            self._var_value = weight * close + (1.0 - weight) * self._var_value

        percent_fraction = float(self.config.percent) * 0.01
        raw_long_stop = self._var_value * (1.0 - percent_fraction)
        raw_short_stop = self._var_value * (1.0 + percent_fraction)
        previous_long_stop = self._long_stop if self._long_stop is not None else raw_long_stop
        previous_short_stop = (
            self._short_stop if self._short_stop is not None else raw_short_stop
        )
        self._long_stop = (
            max(raw_long_stop, previous_long_stop)
            if self._var_value > previous_long_stop
            else raw_long_stop
        )
        self._short_stop = (
            min(raw_short_stop, previous_short_stop)
            if self._var_value < previous_short_stop
            else raw_short_stop
        )

        if self._direction == -1 and self._var_value > previous_short_stop:
            self._direction = 1
        elif self._direction == 1 and self._var_value < previous_long_stop:
            self._direction = -1
        trend_stop = self._long_stop if self._direction == 1 else self._short_stop
        if self._var_value > trend_stop:
            ott = trend_stop * (200.0 + float(self.config.percent)) / 200.0
        else:
            ott = trend_stop * (200.0 - float(self.config.percent)) / 200.0

        enter_long = close_long = False
        if trade and self._previous_close is not None and self._previous_ott is not None:
            enter_long = self._previous_close <= self._previous_ott and close > ott
            close_long = self._previous_close >= self._previous_ott and close < ott
        self._previous_close = close
        self._previous_ott = ott
        return enter_long, close_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bugra-dual-kinetic-moving-average", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bugra-dual-kinetic-moving-average", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def _loss_stop_hit(self, close: float) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions or not self.portfolio.is_net_long(self.config.instrument_id):
            return False
        return close <= float(positions[0].avg_px_open) * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._gains.clear()
        self._losses.clear()
        self._previous_close = None
        self._var_value = 0.0
        self._long_stop = None
        self._short_stop = None
        self._direction = 1
        self._previous_ott = None

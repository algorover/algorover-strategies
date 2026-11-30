from __future__ import annotations

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _VolumeWeightedMovingAverage:
    """Rolling volume-weighted moving average matching Pine ``ta.vwma``."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._samples: deque[tuple[float, float]] = deque(maxlen=length)
        self._weighted_sum = 0.0
        self._volume_sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._samples) == self.length

    @property
    def value(self) -> float:
        if self._volume_sum == 0.0:
            return float("nan")
        return self._weighted_sum / self._volume_sum

    def update(self, price: float, volume: float) -> None:
        if len(self._samples) == self.length:
            old_price, old_volume = self._samples[0]
            self._weighted_sum -= old_price * old_volume
            self._volume_sum -= old_volume
        self._samples.append((price, volume))
        self._weighted_sum += price * volume
        self._volume_sum += volume

    def reset(self) -> None:
        self._samples.clear()
        self._weighted_sum = 0.0
        self._volume_sum = 0.0


class CloseOpenVwmaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 66
    warmup_days: PositiveInt = 90


class CloseOpenVwmaCrossLong(Strategy):
    """Long-only close VWMA vs open VWMA momentum crossover.

    FMZ index 5409 (趋势跟踪均线交叉策略Trend-Tracking-Moving-Average-Crossover-Strategy.md).
    Pine ``maMomentum = vwma(close) > vwma(open) ? 1 : -1``; ``crossover(maMomentum, 0)``
    enters long; ``crossunder`` closes long. Default Pine MA type is VWMA with 66 bars.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. Display-only bgcolor/plot inputs omitted.
    """

    def __init__(self, config: CloseOpenVwmaCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        length = int(config.ma_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._close_vwma = _VolumeWeightedMovingAverage(length)
        self._open_vwma = _VolumeWeightedMovingAverage(length)
        self._prev_momentum: int | None = None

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
        enter, exit_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if enter and not is_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()
        self._close_vwma.update(close, volume)
        self._open_vwma.update(open_, volume)
        enter = exit_sig = False
        if self._close_vwma.initialized and self._open_vwma.initialized:
            momentum = 1 if self._close_vwma.value > self._open_vwma.value else -1
            if self._prev_momentum is not None and trade:
                enter = self._prev_momentum <= 0 and momentum > 0
                exit_sig = self._prev_momentum >= 0 and momentum < 0
            self._prev_momentum = momentum
        return enter, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        assert self.instrument is not None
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
                strategy_slug="close-open-vwma-cross-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-open-vwma-cross-long", instrument_id=str(self.config.instrument_id),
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
        self._close_vwma.reset()
        self._open_vwma.reset()
        self._prev_momentum = None

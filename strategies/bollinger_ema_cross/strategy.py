from __future__ import annotations

from collections import deque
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


def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Match PineScript crossover semantics for two initialized series."""
    return previous_fast <= previous_slow and fast > slow


def crossunder(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Match PineScript crossunder semantics for two initialized series."""
    return previous_fast >= previous_slow and fast < slow


class _SimpleMovingAverage:
    """Maintain a close-based SMA without depending on an indicator enum."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque()
        self._sum = 0.0
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._period

    def update(self, value: float) -> None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self._period:
            self._sum -= self._values.popleft()
        if self.initialized:
            self.value = self._sum / self._period


class BollingerEmaCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 20
    ema_period: PositiveInt = 9
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 30


class BollingerEmaCross(Strategy):
    """Trade the EMA crossover of the Bollinger basis as a long-only strategy.

    FMZ 432096 uses the close for both a 20-bar SMA Bollinger basis and a
    9-bar EMA. It enters long when the EMA crosses above the basis and closes
    the position when the EMA crosses below it. The commented Bollinger
    deviation bands do not participate in the source signals.
    """

    def __init__(self, config: BollingerEmaCrossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = _SimpleMovingAverage(int(config.sma_period))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._previous_sma = 0.0
        self._previous_ema = 0.0
        self._has_previous_pair = False
        self._bars_in_position = 0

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
        if self._has_pending():
            return
        buy, sell = signals or (False, False)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        close = bar.close.as_double()
        if is_long:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                if close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0) or \
                   self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        if sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars_in_position = 0
        elif buy and not is_long:
            self._enter_long(close)
            self._bars_in_position = 0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._sma.update(close)
        self._ema.update_raw(close)
        if not self._sma.initialized or not self._ema.initialized:
            return None

        sma = self._sma.value
        ema = float(self._ema.value)
        if not self._has_previous_pair:
            self._previous_sma = sma
            self._previous_ema = ema
            self._has_previous_pair = True
            return None

        buy = crossover(self._previous_ema, self._previous_sma, ema, sma)
        sell = crossunder(self._previous_ema, self._previous_sma, ema, sma)
        self._previous_sma = sma
        self._previous_ema = ema
        if not trade:
            return None
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-ema-cross", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-ema-cross",
            instrument_id=str(self.config.instrument_id), context={
                "current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma = _SimpleMovingAverage(int(self.config.sma_period))
        self._ema = ExponentialMovingAverage(int(self.config.ema_period))
        self._previous_sma = 0.0
        self._previous_ema = 0.0
        self._has_previous_pair = False
        self._bars_in_position = 0

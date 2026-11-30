from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrVolatilityVolumeSmaFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    volatility_factor: PositiveFloat = 1.2
    volume_sma_length: PositiveInt = 50
    fast_sma_length: PositiveInt = 5
    slow_sma_length: PositiveInt = 20
    min_range_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30


class AtrVolatilityVolumeSmaFlip(Strategy):
    """ATR spike, volume, range, SMA trend and bullish bar filter flip.

    FMZ index 4704 (日内可扩展波动率交易策略-Intraday-Scalable-Volatility-Trading-Strategy.md).
    Long when ATR exceeds prior ATR times factor, volume above SMA, bar range above
    threshold, fast SMA above slow, and close above open; symmetric short below trend.
    Long exits on fast SMA crossing above slow; short exits on fast crossing below slow
    (Pine ``crossover``/``crossunder`` literals). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Pine absolute ``range > 0.005`` mapped to
    ``min_range_pct=0.5`` (percent of close).

    Changelog:
    - 2026-08-19: initial port.
    """

    def __init__(self, config: AtrVolatilityVolumeSmaFlipConfig) -> None:
        super().__init__(config)
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period))
        self._volume_sma = SimpleMovingAverage(int(config.volume_sma_length))
        self._fast_sma = SimpleMovingAverage(int(config.fast_sma_length))
        self._slow_sma = SimpleMovingAverage(int(config.slow_sma_length))
        self._prev_atr: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        enter_long, enter_short, exit_long, exit_short, close = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if enter_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif enter_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._atr.update_raw(high, low, close)
        self._volume_sma.update_raw(volume)
        self._fast_sma.update_raw(close)
        self._slow_sma.update_raw(close)

        if not (
            self._atr.initialized
            and self._volume_sma.initialized
            and self._fast_sma.initialized
            and self._slow_sma.initialized
            and self._prev_atr is not None
            and self._prev_fast is not None
            and self._prev_slow is not None
        ):
            if self._atr.initialized:
                self._prev_atr = float(self._atr.value)
            if self._fast_sma.initialized:
                self._prev_fast = float(self._fast_sma.value)
            if self._slow_sma.initialized:
                self._prev_slow = float(self._slow_sma.value)
            return None

        atr_val = float(self._atr.value)
        fast_val = float(self._fast_sma.value)
        slow_val = float(self._slow_sma.value)
        high_vol = atr_val > float(self.config.volatility_factor) * self._prev_atr
        volume_ok = volume > float(self._volume_sma.value)
        range_ok = (high - low) > close * float(self.config.min_range_pct) / 100.0
        is_bullish = fast_val > slow_val
        catalyst = close > open_
        base = high_vol and volume_ok and range_ok and catalyst

        enter_long = base and is_bullish
        enter_short = base and not is_bullish
        exit_long = self._prev_fast <= self._prev_slow and fast_val > slow_val
        exit_short = self._prev_fast >= self._prev_slow and fast_val < slow_val

        self._prev_atr = atr_val
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade:
            return None
        return enter_long, enter_short, exit_long, exit_short, close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
                strategy_slug="atr-volatility-volume-sma-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-volatility-volume-sma-flip",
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
        self._atr.reset()
        self._volume_sma.reset()
        self._fast_sma.reset()
        self._slow_sma.reset()
        self._prev_atr = None
        self._prev_fast = None
        self._prev_slow = None

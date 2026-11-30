from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BacktestStartSmaCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 28
    slow_length: PositiveInt = 56
    start_year: PositiveInt = 2018
    start_month: PositiveInt = 1
    start_day: PositiveInt = 1
    warmup_days: PositiveInt = 120


class BacktestStartSmaCrossFlip(Strategy):
    """SMA crossover flip gated by a configurable backtest start timestamp.

    FMZ index 4377 (定制化回测启动时间策略Customizable-Backtest-Start-Time-Strategy.md).
    Executable Pine: ``crossover(sma14,sma28)`` long and ``crossunder`` short only after
    ``startTime``. Source ``period: 2d`` → ``1-DAY-LAST-EXTERNAL`` (Binance no 2d);
    SMA lengths scaled ×2. Hour/minute inputs default to zero UTC.
    """

    def __init__(self, config: BacktestStartSmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        try:
            start = datetime(
                int(config.start_year),
                int(config.start_month),
                int(config.start_day),
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError("start date is invalid") from exc
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._start_timestamp_ns = int(start.timestamp() * 1_000_000_000)
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if bar.ts_event < self._start_timestamp_ns:
            self._advance(bar.close.as_double(), trade=False)
            return
        long_sig, short_sig = self._advance(bar.close.as_double(), trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if prev_fast is not None and prev_slow is not None:
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                short_sig = prev_fast >= prev_slow and fast_val < slow_val
        if self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return long_sig, short_sig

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
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="backtest-start-sma-cross-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="backtest-start-sma-cross-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None

from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-cross-long-close"


class EmaSmaCrossLongCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_sma_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSmaCrossLongClose(Strategy):
    """EMA/SMA crossover long with opposite-cross flat exit.

    FMZ index 4135 (多类型移动平均线交易策略Dual-Moving-Average-Crossover-Strategy-with-Multi-Type-Moving-Averages.md).
    Executable Pine: ``crossover(ma1, ma2)`` opens long; ``crossunder`` closes via
    ``strategy.close``. Defaults EMA(9) and SMA(21) on close; optional MA3 filter is off in
    Pine defaults and omitted here. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replaces
    Pine equity sizing). Added risk exit: ``stop_loss_pct`` below the actual
    average fill, checked on completed bars; a hit (or a long without a
    strategy position record, e.g. after a restart) cancels orders and latches
    reduce-only closes until actually flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop and exit latch.
    """

    def __init__(self, config: EmaSmaCrossLongCloseConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_sma_length:
            raise ValueError("fast_ema_length must be less than slow_sma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._last_consumed_bar_ts: int | None = None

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
        if signals is None:
            # 重复或晚到的旧 Bar 也不能继续参与止损和订单决策。
            return
        enter_long, close_long = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if (
            is_long
            and not self._exit_pending
            and self._stop_hit(long=True, high=bar.high.as_double(), low=bar.low.as_double())
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending():
            return
        close = bar.close.as_double()
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        del trade
        # 两类回调共用同一消费水位；None 与“有效但无信号”的二元组明确区分。
        if self._last_consumed_bar_ts is not None and bar.ts_event <= self._last_consumed_bar_ts:
            return None
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        enter_long = close_long = False
        if self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if prev_fast is not None and prev_slow is not None:
                enter_long = prev_fast <= prev_slow and fast_val > slow_val
                close_long = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        self._last_consumed_bar_ts = bar.ts_event
        return enter_long, close_long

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False
        self._last_consumed_bar_ts = None

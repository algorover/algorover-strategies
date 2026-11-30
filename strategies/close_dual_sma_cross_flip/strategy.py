from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CloseDualSmaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 45
    warmup_days: PositiveInt = 90


class CloseDualSmaCrossFlip(Strategy):
    """Close crossing both SMAs same bar with prev-bar stop exits.

    FMZ index 3579 (The-moving-average-crossover-strategy-is-a-quantitative-trading-strategy.md).
    Executable Pine: ``crossover(close, fast_sma) and crossover(close, slow_sma)`` for long,
    symmetric crossunder for short; ``strategy.exit`` uses prior daily ``low[1]``/``high[1]``
    as stop on the signal bar. On a 1d chart that is the previous bar high/low. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Same-bar flip on opposite dual-cross signals.

    Changelog:
    - 2026-08-17: always advance indicators; pending-gate blocks new entries only, not the
      opposite-cross flip close.
    """

    def __init__(self, config: CloseDualSmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_bar_high: float | None = None
        self._prev_bar_low: float | None = None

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

        buy_sig, sell_sig = self._advance(bar, trade=True)
        if not buy_sig and not sell_sig:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if buy_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._has_pending():
                return
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
            return

        if sell_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._has_pending():
                return
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        buy_sig = sell_sig = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and prev_close is not None
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            cross_up_fast = prev_close <= prev_fast and close > fast_val
            cross_up_slow = prev_close <= prev_slow and close > slow_val
            cross_dn_fast = prev_close >= prev_fast and close < fast_val
            cross_dn_slow = prev_close >= prev_slow and close < slow_val
            buy_sig = cross_up_fast and cross_up_slow
            sell_sig = cross_dn_fast and cross_dn_slow
        if self._fast.initialized and self._slow.initialized:
            self._prev_close = close
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
            self._prev_bar_high = bar.high.as_double()
            self._prev_bar_low = bar.low.as_double()
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_slug="close-dual-sma-cross-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-dual-sma-cross-flip", instrument_id=str(self.config.instrument_id),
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
        self._fast.reset()
        self._slow.reset()
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._prev_bar_high = None
        self._prev_bar_low = None

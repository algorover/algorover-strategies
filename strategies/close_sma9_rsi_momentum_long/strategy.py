from __future__ import annotations

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return (prev_a <= prev_b and a > b) or (prev_a >= prev_b and a < b)


class CloseSma9RsiMomentumLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 27
    mid_length: PositiveInt = 150
    slow_length: PositiveInt = 300
    rsi_length: PositiveInt = 42
    rsi_entry_min: PositiveFloat = 50.0
    rsi_take_profit: PositiveFloat = 70.0
    rsi_stop: PositiveFloat = 30.0
    warmup_days: PositiveInt = 30


class CloseSma9RsiMomentumLong(Strategy):
    """Close cross fast SMA long with MA momentum and RSI exits.

    FMZ index 3644 (Short-term-Trading-Strategy-Based-on-Trend-Following.md).
    Pine long on ``cross(close, sma(9))`` with ``sma(50) > sma(100)`` and ``RSI > 50``;
    ``strategy.close`` when ``RSI > 70`` or ``RSI < 30``. Long-only; date window omitted.
    Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); lengths scaled
    3× (9→27, 50→150, 100→300, RSI 14→42). ``notional_fraction`` replaces Pine 30%
    equity sizing.

    Review 2026-08-17: Pine ``cross(close, sma)`` is bidirectional, not crossover;
    advance indicators first then ``entry`` before RSI ``close`` (same-bar TP would
    otherwise re-open).
    """

    def __init__(self, config: CloseSma9RsiMomentumLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._mid = SimpleMovingAverage(int(config.mid_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_fast: float | None = None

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

        close = bar.close.as_double()
        long_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if long_sig and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            is_long = True

        if is_long and self._rsi.initialized:
            rsi_val = float(self._rsi.value)
            if rsi_val > float(self.config.rsi_take_profit) or rsi_val < float(self.config.rsi_stop):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        self._fast.update_raw(close)
        self._mid.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)

        long_sig = False
        if (
            trade
            and self._fast.initialized
            and self._mid.initialized
            and self._slow.initialized
            and self._rsi.initialized
            and prev_close is not None
            and prev_fast is not None
        ):
            fast = float(self._fast.value)
            mid = float(self._mid.value)
            slow = float(self._slow.value)
            rsi_val = float(self._rsi.value)
            bullish = crossed(prev_close, prev_fast, close, fast)
            momentum = mid > slow
            long_sig = bullish and momentum and rsi_val > float(self.config.rsi_entry_min)

        if self._fast.initialized:
            self._prev_close = close
            self._prev_fast = float(self._fast.value)
        return long_sig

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
                strategy_slug="close-sma9-rsi-momentum-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-sma9-rsi-momentum-long", instrument_id=str(self.config.instrument_id),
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
        self._mid.reset()
        self._slow.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_fast = None

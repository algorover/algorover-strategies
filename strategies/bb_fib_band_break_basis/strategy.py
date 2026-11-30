from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbFibBandBreakBasisConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 15
    bb_mult: PositiveFloat = 2.0
    fib_lookback: PositiveInt = 38
    fib_0_input: float = 0.0
    fib_100_input: float = 1.0
    warmup_days: PositiveInt = 30


class BbFibBandBreakBasis(Strategy):
    """BB band break gated by 50-bar Fibonacci levels; exit on basis cross.

    FMZ index 4475 (布林带和斐波那契交易策略Bollinger-Bands-and-Fibonacci-Trading-Strategy.md).
    Pine: long when ``crossover(close, upper) and low > fib_low`` and not in a
    short; short when ``crossunder(close, lower) and high < fib_high`` and not in
    a long; ``strategy.close`` on ``crossunder(close, basis)`` / ``crossover(close,
    basis)``. Fibonacci inputs are divided by 100 in source (defaults 0.0 / 1.0 →
    0 / 0.01). Opposite-side entries wait for the basis exit (not a same-bar flip).
    Source ``period: 45m`` (Binance no 45m) → ``1-HOUR-LAST-EXTERNAL``; bar-count
    lengths rescaled ×45/60.
    """

    def __init__(self, config: BbFibBandBreakBasisConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        fib_len = int(config.fib_lookback)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._highs: deque[float] = deque(maxlen=fib_len)
        self._lows: deque[float] = deque(maxlen=fib_len)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_basis: float | None = None
        self._long_position = False
        self._short_position = False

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
            return
        long_sig, short_sig, long_exit, short_exit = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        if long_sig and not self._short_position:
            if not self.portfolio.is_net_long(trade_id) and not self._has_pending():
                if self.portfolio.is_net_short(trade_id):
                    self.close_all_positions(trade_id, reduce_only=True)
                self._enter(OrderSide.BUY, close)
            self._long_position = True
            self._short_position = False
        if short_sig and not self._long_position:
            if not self.portfolio.is_net_short(trade_id) and not self._has_pending():
                if self.portfolio.is_net_long(trade_id):
                    self.close_all_positions(trade_id, reduce_only=True)
                self._enter(OrderSide.SELL, close)
            self._short_position = True
            self._long_position = False
        if long_exit:
            if self.portfolio.is_net_long(trade_id):
                self.close_all_positions(trade_id, reduce_only=True)
            self._long_position = False
        if short_exit:
            if self.portfolio.is_net_short(trade_id):
                self.close_all_positions(trade_id, reduce_only=True)
            self._short_position = False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_basis = self._prev_basis

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        bb_len = int(self.config.bb_length)
        fib_len = int(self.config.fib_lookback)
        if len(self._closes) < bb_len or len(self._highs) < fib_len:
            return None

        window = list(self._closes)
        basis = sum(window) / bb_len
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev
        fib_range = max(self._highs) - min(self._lows)
        fib_0 = float(self.config.fib_0_input) / 100.0
        fib_100 = float(self.config.fib_100_input) / 100.0
        fib_high = max(self._highs) - fib_range * fib_0
        fib_low = min(self._lows) + fib_range * fib_100

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_basis = basis
        if prev_close is None or prev_upper is None or prev_lower is None or prev_basis is None:
            return None

        long_sig = _crossed_over(prev_close, prev_upper, close, upper) and low > fib_low
        short_sig = _crossed_under(prev_close, prev_lower, close, lower) and high < fib_high
        long_exit = _crossed_under(prev_close, prev_basis, close, basis)
        short_exit = _crossed_over(prev_close, prev_basis, close, basis)
        if not trade:
            return False, False, False, False
        return long_sig, short_sig, long_exit, short_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
            emit_order_sizing_rejection(strategy_slug='bb-fib-band-break-basis', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-fib-band-break-basis', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_basis = None
        self._long_position = False
        self._short_position = False

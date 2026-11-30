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


class BbLowerSmaCrossTrailFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 15
    bb_mult: PositiveFloat = 2.0
    sma_fast_length: PositiveInt = 14
    sma_slow_length: PositiveInt = 55
    trail_activation_pct: PositiveFloat = 0.05
    trail_offset_pct: PositiveFloat = 0.006
    warmup_days: PositiveInt = 90


class BbLowerSmaCrossTrailFlip(Strategy):
    """Lower Bollinger cross entries filtered by SMA stack with trailing exit.

    FMZ index 4275 (Quantitative-Trading-Strategy-Based-on-Multiple-Indicators.md).
    Long when SMA14 above SMA55 and close crosses over lower band; short when SMA14
    below SMA55 and close crosses under lower band. Exit via trailing stop once the
    slow SMA crosses the fast SMA (Pine ``trail_points=45`` / ``trail_offset=5``
    converted to percent of price). Unused point stop/take variables omitted.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbLowerSmaCrossTrailFlipConfig) -> None:
        super().__init__(config)
        if config.sma_fast_length >= config.sma_slow_length:
            raise ValueError("sma_fast_length must be less than sma_slow_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        maxlen = max(
            int(config.bb_length),
            int(config.sma_fast_length),
            int(config.sma_slow_length),
        )
        self._closes: deque[float] = deque(maxlen=maxlen + 1)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_sma_fast = 0.0
        self._prev_sma_slow = 0.0
        self._trail_active = False
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_stop = 0.0
        self._entry_price = 0.0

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long:
            if state["long_exit_cross"]:
                self._trail_active = True
            if self._trail_active:
                activation = self._entry_price * (1.0 + float(self.config.trail_activation_pct) / 100.0)
                if high >= activation:
                    offset = close * float(self.config.trail_offset_pct) / 100.0
                    self._trail_peak = max(self._trail_peak, high)
                    self._trail_stop = max(self._trail_stop, self._trail_peak - offset)
                if self._trail_stop > 0.0 and low <= self._trail_stop:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._reset_trail()
                    is_long = False

        if is_short:
            if state["short_exit_cross"]:
                self._trail_active = True
            if self._trail_active:
                activation = self._entry_price * (1.0 - float(self.config.trail_activation_pct) / 100.0)
                if low <= activation:
                    offset = close * float(self.config.trail_offset_pct) / 100.0
                    self._trail_floor = min(self._trail_floor if self._trail_floor > 0 else low, low)
                    trail_stop = self._trail_floor + offset
                    self._trail_stop = trail_stop if self._trail_stop == 0.0 else min(self._trail_stop, trail_stop)
                if self._trail_stop > 0.0 and high >= self._trail_stop:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._reset_trail()
                    is_short = False

        if state["long_entry"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._entry_price = close
            self._reset_trail()
        elif state["short_entry"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._entry_price = close
            self._reset_trail()

    def _bb_bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        values = list(self._closes)[-bb_len:]
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        if deviation <= 1e-5:
            deviation = 1e-5
        mult = float(self.config.bb_mult)
        return basis - mult * deviation, basis, basis + mult * deviation

    def _sma(self, length: int) -> float | None:
        if len(self._closes) < length:
            return None
        values = list(self._closes)[-length:]
        return sum(values) / len(values)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bb_bands()
        sma_fast = self._sma(int(self.config.sma_fast_length))
        sma_slow = self._sma(int(self.config.sma_slow_length))
        if bands is None or sma_fast is None or sma_slow is None:
            self._prev_close = close
            if sma_fast is not None:
                self._prev_sma_fast = sma_fast
            if sma_slow is not None:
                self._prev_sma_slow = sma_slow
            if bands is not None:
                self._prev_lower = bands[0]
            return None
        lower, _, _ = bands
        long_cross = (
            self._prev_close is not None
            and self._prev_lower is not None
            and _crossed_over(self._prev_close, self._prev_lower, close, lower)
        )
        short_cross = (
            self._prev_close is not None
            and self._prev_lower is not None
            and _crossed_under(self._prev_close, self._prev_lower, close, lower)
        )
        long_exit_cross = _crossed_over(self._prev_sma_slow, self._prev_sma_fast, sma_slow, sma_fast)
        short_exit_cross = _crossed_over(self._prev_sma_fast, self._prev_sma_slow, sma_fast, sma_slow)
        result = {
            "long_entry": sma_fast > sma_slow and long_cross,
            "short_entry": sma_fast < sma_slow and short_cross,
            "long_exit_cross": long_exit_cross,
            "short_exit_cross": short_exit_cross,
        }
        self._prev_close = close
        self._prev_lower = lower
        self._prev_sma_fast = sma_fast
        self._prev_sma_slow = sma_slow
        return result

    def _reset_trail(self) -> None:
        self._trail_active = False
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_stop = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-lower-sma-cross-trail-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-lower-sma-cross-trail-flip', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
        self._reset_trail()
        self._entry_price = 0.0

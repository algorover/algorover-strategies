from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def delta(self) -> float:
        return self.line - float(self.signal.value)

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class Bb200MacdEmaStackLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 200
    bb_mult: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    ema_exit: PositiveInt = 20
    macd_delta_entry_threshold: float = 0.01
    entry_stop_pct: PositiveFloat = 0.01175734321249
    warmup_days: PositiveInt = 90


class Bb200MacdEmaStackLong(Strategy):
    """Stacked BB-lower and MACD-delta long entries with EMA and pct exits.

    FMZ index 3329 (Quantitative-Trading-Strategy-Based-on-Bollinger-Bands-and-MACD.md).
    Executable Pine opens long on four OR branches (BB lower reclaim, MACD delta cross
    with band/EMA filters) and closes on ``crossunder(low, ema20) and close < ema20`` or
    ``close < entry / 1.01175734321249`` (~1.16% stop). RSI/plot EMAs omitted from
    orders. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: Bb200MacdEmaStackLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 3)
        self._lows: deque[float] = deque(maxlen=3)
        self._highs: deque[float] = deque(maxlen=3)
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._ema_exit = ExponentialMovingAverage(int(config.ema_exit))
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_delta: float | None = None
        self._prev_ema: float | None = None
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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if signals["exit_ema"] or (
                self._entry_price > 0.0
                and close < self._entry_price / (1.0 + float(self.config.entry_stop_pct))
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                is_long = False
        if not is_long and signals["entry"]:
            self._enter(close)

    def _bands(self) -> tuple[float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        prev_close = self._prev_close
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_delta = self._prev_delta
        prev_ema = self._prev_ema
        self._closes.append(close)
        self._lows.append(low)
        self._highs.append(high)
        self._macd.update_raw(close)
        self._ema_exit.update_raw(close)
        bands = self._bands()
        if bands is None or not self._macd.initialized or not self._ema_exit.initialized:
            if bands is not None:
                upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            if self._macd.initialized:
                self._prev_delta = self._macd.delta
            if self._ema_exit.initialized:
                self._prev_ema = float(self._ema_exit.value)
            self._prev_close = close
            self._prev_low = low
            self._prev_high = high
            return None
        upper, lower = bands
        delta = self._macd.delta
        ema = float(self._ema_exit.value)
        entry = exit_ema = False
        if (
            prev_close is not None
            and prev_lower is not None
            and prev_upper is not None
            and prev_delta is not None
            and prev_low is not None
            and prev_high is not None
            and prev_ema is not None
        ):
            bb_reclaim = prev_close < prev_lower and crossed_over(prev_close, prev_lower, close, lower)
            entry1 = bb_reclaim
            entry2 = crossed_over(prev_delta, 0.0, delta, 0.0) and crossed_over(
                prev_close,
                prev_lower,
                close,
                lower,
            )
            entry3 = (
                crossed_over(prev_delta, 0.0, delta, 0.0)
                and low > ema
                and prev_close < low
            )
            tcu = not crossed_under(prev_close, prev_ema, close, ema)
            entry4 = (
                crossed_over(prev_delta, float(self.config.macd_delta_entry_threshold), delta, float(self.config.macd_delta_entry_threshold))
                and prev_high < prev_upper
                and tcu
            )
            entry = entry1 or entry2 or entry3 or entry4
            exit_ema = crossed_under(prev_low, prev_ema, low, ema) and close < ema
        self._prev_close = close
        self._prev_low = low
        self._prev_high = high
        self._prev_lower = lower
        self._prev_upper = upper
        self._prev_delta = delta
        self._prev_ema = ema
        if not trade:
            return None
        return {"entry": entry, "exit_ema": exit_ema}

    def _enter(self, close: float) -> None:
        qty = self._qty(close)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._entry_price = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="bb200-macd-ema-stack-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb200-macd-ema-stack-long",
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
        self._closes.clear()
        self._lows.clear()
        self._highs.clear()
        self._macd.reset()
        self._ema_exit.reset()
        self._prev_close = None
        self._prev_low = None
        self._prev_high = None
        self._prev_lower = None
        self._prev_upper = None
        self._prev_delta = None
        self._prev_ema = None
        self._entry_price = 0.0

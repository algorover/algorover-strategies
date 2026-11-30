from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self._prev_close: float | None = None
        self._pending: list[float] = []
        self._value: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self._value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self._value = sum(self._pending) / self._length
        else:
            self._value = ((self._length - 1) * self._value + tr) / self._length
        self.value = self._value
        return self._value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._prev_close = None
        self._pending.clear()
        self._value = None
        self.value = None


class AdaptiveVolatilityShortDelayStopConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 2
    slow_ma_length: PositiveInt = 7
    atr_length: PositiveInt = 2
    atr_sensitivity: PositiveFloat = 1.0
    range_percent: PositiveFloat = 0.03
    range_lookback: PositiveInt = 1
    delay_minutes: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30


class AdaptiveVolatilityShortDelayStop(Strategy):
    """Short-only ATR/range filtered SMA breakdown with timed exit and stop.

    FMZ index 4716 — 时间延迟与止损保护的自适应波动率趋势跟踪空头策略-Adaptive-Volatility-Based-Trend-Following-Short-Strategy-with-Time-Delay-and-Stop-Loss-Protection.md.
    Executable Pine enters short when fast SMA is below slow SMA, ATR exceeds its
    smoothed baseline, range filter is inactive, and close crosses under fast SMA.
    Exits on stop-loss or, after ``delayMinutes`` wall-clock delay, when price or
    fast SMA crosses above slow SMA.     Source ``period: 2m`` (unsupported on Binance)
    → ``1-HOUR-LAST-EXTERNAL``; bar-count lengths rescaled ``×2/60`` (50→2, 200→7,
    14→2, 20→1); ``delayMinutes`` kept as wall-clock minutes.

    Changelog:
    - 2026-08-19: Rescale MA/ATR/range lengths for 2m→1h TF remap per §4.0.
    """

    def __init__(self, config: AdaptiveVolatilityShortDelayStopConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow = SimpleMovingAverage(int(config.slow_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_ma = SimpleMovingAverage(int(config.atr_length) * 2)
        self._highs: deque[float] = deque(maxlen=int(config.range_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.range_lookback))
        self._closes: deque[float] = deque(maxlen=int(config.range_lookback))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._short_open = False
        self._entry_price: float | None = None
        self._entry_ts: int | None = None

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        if state == "enter_short" and not self.portfolio.is_net_short(self.config.instrument_id):
            self._enter_short(close, bar.ts_event)
        elif state == "exit_short" and self.portfolio.is_net_short(self.config.instrument_id):
            self._close_short()
        elif (
            self._short_open
            and self._entry_price is not None
            and high >= self._entry_price * (1.0 + float(self.config.stop_loss_pct) / 100.0)
        ):
            self._close_short()

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_ma.update_raw(atr_val)
        if (
            not self._fast.initialized
            or not self._slow.initialized
            or not self._atr.initialized
            or not self._atr_ma.initialized
            or len(self._closes) < int(self.config.range_lookback)
        ):
            self._prev_close = close
            self._prev_fast = float(self._fast.value) if self._fast.initialized else None
            self._prev_slow = float(self._slow.value) if self._slow.initialized else None
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        atr = float(self._atr.value)  # type: ignore[arg-type]
        atr_ma = float(self._atr_ma.value)
        range_high = max(self._highs)
        range_low = min(self._lows)
        range_mid = sum(self._closes) / len(self._closes)
        range_size = 0.0 if range_mid == 0.0 else (range_high - range_low) / range_mid * 100.0
        volatility_ok = atr > atr_ma * float(self.config.atr_sensitivity)
        range_ok = range_size < float(self.config.range_percent)
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._prev_close = close
        self._prev_fast = fast
        self._prev_slow = slow
        if prev_close is None or prev_fast is None or prev_slow is None:
            return None

        cross_down_fma = prev_close >= prev_fast and close < fast
        cross_up_sma = prev_close <= prev_slow and close > slow
        sma_cross_up = prev_fast <= prev_slow and fast > slow
        fma_below_sma = fast < slow
        signal: str | None = None

        if (
            trade
            and fma_below_sma
            and volatility_ok
            and not range_ok
            and cross_down_fma
            and not self._short_open
        ):
            signal = "enter_short"
        elif self._short_open and self._entry_ts is not None:
            delay_ns = int(self.config.delay_minutes) * 60 * 1_000_000_000
            if bar.ts_event >= self._entry_ts + delay_ns and (cross_up_sma or sma_cross_up):
                signal = "exit_short"

        return signal if trade else None

    def _enter_short(self, price: float, ts_event: int) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )
        self._short_open = True
        self._entry_price = price
        self._entry_ts = ts_event

    def _close_short(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._short_open = False
        self._entry_price = None
        self._entry_ts = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
            emit_order_sizing_approved(
                strategy_slug="adaptive-volatility-short-delay-stop",
                instrument_id=str(self.config.instrument_id),
                context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure},
            )
            return quantity
        except (OrderSizingError, ValueError) as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-volatility-short-delay-stop",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._atr_ma.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._short_open = False
        self._entry_price = None
        self._entry_ts = None

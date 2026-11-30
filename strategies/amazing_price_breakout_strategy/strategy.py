from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class PriceBreakoutSignal:
    """Return the completed-bar entry decision and its fixed stop price."""

    entry_side: str | None
    stop_price: float | None
    fast_sma: float
    slow_sma: float | None
    rsi: float
    atr: float


class PriceBreakoutModel:
    """Evaluate the Pine expressions with Wilder RSI and ATR smoothing."""

    def __init__(
        self,
        length: int = 14,
        atr_multiplier: float = 0.75,
        fast_ma_length: int = 15,
        slow_ma_length: int = 30,
        rsi_threshold: float = 50.0,
    ) -> None:
        if length < 1 or fast_ma_length < 1 or slow_ma_length < 1:
            raise ValueError("indicator lengths must be positive")
        if atr_multiplier <= 0.0:
            raise ValueError("atr_multiplier must be positive")
        self.length = length
        self.atr_multiplier = atr_multiplier
        self.fast_ma_length = fast_ma_length
        self.slow_ma_length = slow_ma_length
        self.rsi_threshold = rsi_threshold
        self._closes: deque[float] = deque(maxlen=max(fast_ma_length, slow_ma_length))
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._true_ranges: list[float] = []
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._atr: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> PriceBreakoutSignal | None:
        """Append one completed OHLC bar and return a decision once required indicators are ready."""
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("bar prices are inconsistent")

        previous_open = self._previous_open
        previous_close = self._previous_close
        bullish = (
            previous_open is not None
            and previous_close is not None
            and previous_close < previous_open
            and close > open_price
            and previous_close < open_price
            and close > previous_open
        )
        bearish = (
            previous_open is not None
            and previous_close is not None
            and previous_close > previous_open
            and close < open_price
            and previous_close > open_price
            and close < previous_open
        )

        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
            change = close - previous_close
            self._update_rsi(max(change, 0.0), max(-change, 0.0))
        self._update_atr(true_range)
        self._closes.append(close)
        self._previous_open = open_price
        self._previous_close = close

        if len(self._closes) < self.fast_ma_length or self._atr is None:
            return None
        rsi = self._current_rsi()
        if rsi is None:
            return None

        closes = list(self._closes)
        fast_sma = sum(closes[-self.fast_ma_length :]) / self.fast_ma_length
        slow_sma = None
        if len(closes) >= self.slow_ma_length:
            slow_sma = sum(closes[-self.slow_ma_length :]) / self.slow_ma_length

        entry_side = None
        if bullish and previous_close is not None and previous_close > fast_sma and rsi > self.rsi_threshold:
            entry_side = "BUY"
        elif bearish and previous_close is not None and previous_close < fast_sma and rsi < self.rsi_threshold:
            entry_side = "SELL"
        adjusted_atr = self._atr * self.atr_multiplier
        stop_price = None
        if entry_side == "BUY":
            stop_price = close - adjusted_atr
        elif entry_side == "SELL":
            stop_price = close + adjusted_atr
        return PriceBreakoutSignal(entry_side, stop_price, fast_sma, slow_sma, rsi, adjusted_atr)

    def _update_atr(self, true_range: float) -> None:
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.length:
                self._atr = sum(self._true_ranges) / self.length
            return
        self._atr = ((self._atr * (self.length - 1)) + true_range) / self.length

    def _update_rsi(self, gain: float, loss: float) -> None:
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self.length:
                self._average_gain = sum(self._gains) / self.length
                self._average_loss = sum(self._losses) / self.length
            return
        self._average_gain = ((self._average_gain * (self.length - 1)) + gain) / self.length
        self._average_loss = ((self._average_loss * (self.length - 1)) + loss) / self.length

    def _current_rsi(self) -> float | None:
        if self._average_gain is None or self._average_loss is None:
            return None
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else None
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))

    def reset(self) -> None:
        """Restore all rolling state to its pre-data values."""
        self.__init__(
            self.length,
            self.atr_multiplier,
            self.fast_ma_length,
            self.slow_ma_length,
            self.rsi_threshold,
        )


def protective_stop_touched(side: str, stop_price: float, high: float, low: float) -> bool:
    """Return whether a completed bar crossed the active source stop."""
    if side == "LONG":
        return low <= stop_price
    if side == "SHORT":
        return high >= stop_price
    raise ValueError("side must be LONG or SHORT")


class AmazingPriceBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 440424 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 0.75
    fast_ma_length: PositiveInt = 15
    slow_ma_length: PositiveInt = 30
    rsi_threshold: PositiveFloat = 50.0
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AmazingPriceBreakoutStrategy(Strategy):
    """Trade source engulfing signals with SMA, RSI, and fixed ATR stops."""

    def __init__(self, config: AmazingPriceBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.model = PriceBreakoutModel(
            config.length,
            config.atr_multiplier,
            config.fast_ma_length,
            config.slow_ma_length,
            config.rsi_threshold,
        )
        self._active_stop: float | None = None
        self._tracked_side: str | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        signal = self.model.update(
            bar.open.as_double(),
            high,
            low,
            bar.close.as_double(),
        )
        close = bar.close.as_double()
        if not allow_orders or signal is None:
            return

        position_side = self._position_side()
        if position_side is None and not self._has_pending_orders():
            self._active_stop = None
            self._tracked_side = None
        if position_side is not None and self._active_stop is not None:
            if protective_stop_touched(position_side, self._active_stop, high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if signal.entry_side is None or self._has_pending_orders():
            return

        desired_side = "LONG" if signal.entry_side == "BUY" else "SHORT"
        if position_side == desired_side:
            # Pine refreshes the exit stop whenever the same-side condition repeats.
            self._active_stop = signal.stop_price
            return
        self._submit_entry(signal.entry_side, close, reversing=position_side is not None)
        self._active_stop = signal.stop_price
        self._tracked_side = desired_side

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal_side: str, price: float, *, reversing: bool) -> None:
        """Submit one source unit, doubled only when reversing a net position."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if reversing else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="amazing-price-breakout-strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="amazing-price-breakout-strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        side = OrderSide.BUY if signal_side == "BUY" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._active_stop = None
        self._tracked_side = None

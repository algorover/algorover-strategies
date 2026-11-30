from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class RsiDecision:
    """Return the completed-bar RSI signal and active stop crossings."""

    rsi: float | None
    go_long: bool
    go_short: bool
    long_stop: bool
    short_stop: bool


class WilderRsi:
    """Calculate the Wilder-smoothed RSI used by PineScript v4."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        self.period = period
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Append one close and return RSI after the source warm-up completes."""
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return None
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))

    def reset(self) -> None:
        """Clear all accumulated closes and Wilder averages."""
        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


class RsiMeanReversionSignal:
    """Preserve the source RSI crossings and signal-price stop series."""

    def __init__(
        self,
        rsi_period: int = 14,
        stop_loss_pct: float = 5.0,
        oversold: float = 30.0,
        overbought: float = 60.0,
    ) -> None:
        if stop_loss_pct <= 0.0:
            raise ValueError("stop_loss_pct must be positive")
        if not 0.0 < oversold < overbought < 100.0:
            raise ValueError("RSI thresholds must satisfy 0 < oversold < overbought < 100")
        self.rsi = WilderRsi(rsi_period)
        self.stop_loss_pct = stop_loss_pct
        self.oversold = oversold
        self.overbought = overbought
        self._previous_rsi: float | None = None
        self._last_long_index: int | None = None
        self._last_short_index: int | None = None
        self._last_long_close: float | None = None
        self._last_short_close: float | None = None
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._previous_long_stop: float | None = None
        self._previous_short_stop: float | None = None
        self._bar_index = -1

    def update(self, high: float, low: float, close: float) -> RsiDecision:
        """Append one completed bar and return source-equivalent decisions."""
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        self._bar_index += 1
        current_rsi = self.rsi.update(close)
        go_long = (
            current_rsi is not None
            and self._previous_rsi is not None
            and self._previous_rsi >= self.oversold
            and current_rsi < self.oversold
        )
        go_short = (
            current_rsi is not None
            and self._previous_rsi is not None
            and self._previous_rsi <= self.overbought
            and current_rsi > self.overbought
        )

        if go_long:
            self._last_long_index = self._bar_index
            self._last_long_close = close
        if go_short:
            self._last_short_index = self._bar_index
            self._last_short_close = close

        long_is_latest = self._is_latest(self._last_long_index, self._last_short_index)
        short_is_latest = self._is_latest(self._last_short_index, self._last_long_index)
        current_long_stop = (
            self._last_long_close * (1.0 - self.stop_loss_pct / 100.0)
            if self._last_long_close is not None
            else None
        )
        current_short_stop = (
            self._last_short_close * (1.0 + self.stop_loss_pct / 100.0)
            if self._last_short_close is not None
            else None
        )
        long_stop = (
            long_is_latest
            and current_long_stop is not None
            and self._previous_long_stop is not None
            and self._previous_low is not None
            and self._previous_low >= self._previous_long_stop
            and low < current_long_stop
        )
        short_stop = (
            short_is_latest
            and current_short_stop is not None
            and self._previous_short_stop is not None
            and self._previous_high is not None
            and self._previous_high <= self._previous_short_stop
            and high > current_short_stop
        )

        self._previous_rsi = current_rsi
        self._previous_low = low
        self._previous_high = high
        self._previous_long_stop = current_long_stop
        self._previous_short_stop = current_short_stop
        return RsiDecision(current_rsi, go_long, go_short, long_stop, short_stop)

    @staticmethod
    def _is_latest(candidate: int | None, other: int | None) -> bool:
        # Pine barssince comparisons remain undefined until both signals occurred.
        return candidate is not None and other is not None and candidate > other

    def reset(self) -> None:
        """Clear indicator, signal, and stop-crossing state."""
        self.rsi.reset()
        self._previous_rsi = None
        self._last_long_index = None
        self._last_short_index = None
        self._last_long_close = None
        self._last_short_close = None
        self._previous_low = None
        self._previous_high = None
        self._previous_long_stop = None
        self._previous_short_stop = None
        self._bar_index = -1


class RsiMeanReversionTradingStrategyConfig(StrategyConfig, frozen=True):
    """FMZ 426479 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 60.0
    strategy_mode: str = "long_short"
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 15
    trade_start_ns: PositiveInt = 1


class RsiMeanReversionTradingStrategy(Strategy):
    """Trade the source daily RSI crossings with signal-close protective stops."""

    def __init__(self, config: RsiMeanReversionTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.strategy_mode not in {"long_only", "long_short", "short_only"}:
            raise ValueError("strategy_mode must be long_only, long_short, or short_only")
        self.instrument: Instrument | None = None
        self.signal = RsiMeanReversionSignal(
            rsi_period=config.rsi_period,
            stop_loss_pct=float(config.stop_loss_pct),
            oversold=float(config.oversold),
            overbought=float(config.overbought),
        )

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

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        decision = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return

        if decision.go_long:
            self._handle_long_signal(stopped=decision.long_stop)
        elif decision.go_short:
            self._handle_short_signal(stopped=decision.short_stop)
        else:
            if decision.long_stop and self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if decision.short_stop and self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _handle_long_signal(self, *, stopped: bool) -> None:
        """Apply the source long entry, short close, and same-bar stop ordering."""
        mode = self.config.strategy_mode
        if self.portfolio.is_net_short(self.config.instrument_id) and mode != "long_only":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if stopped:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if mode != "short_only" and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_entry(OrderSide.BUY)

    def _handle_short_signal(self, *, stopped: bool) -> None:
        """Apply the source short entry, long close, and same-bar stop ordering."""
        mode = self.config.strategy_mode
        if self.portfolio.is_net_long(self.config.instrument_id) and mode != "short_only":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if stopped:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if mode != "long_only" and not self.portfolio.is_net_short(self.config.instrument_id):
            self._submit_entry(OrderSide.SELL)

    def _submit_entry(self, side: OrderSide) -> None:
        """Submit one market entry using the configured representable quantity."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.quantity), round_down=True)
        except ValueError:
            self.log.warning("Entry quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()

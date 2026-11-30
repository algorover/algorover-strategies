from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SourceName = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]


@dataclass(frozen=True)
class SignalValues:
    """Contain the six values used by each FMZ entry signal."""

    ema_fast: float
    ema_slow: float
    macd_line: float
    macd_signal: float
    macd_slope: float
    adx: float
    rsi_signal: float


def entry_direction(values: SignalValues) -> OrderSide | None:
    """Return the FMZ entry direction, with the long condition evaluated first."""
    long_signal = (
        values.ema_fast > values.ema_slow
        and values.macd_line < 0.5
        and values.adx > 20.0
        and values.macd_slope > 0.0
        and values.macd_signal > -0.1
        and values.rsi_signal > 40.0
    )
    if long_signal:
        return OrderSide.BUY

    short_signal = (
        values.ema_fast < values.ema_slow
        and values.macd_line > -0.5
        and values.adx > 20.0
        and values.macd_signal < 0.0
        and values.macd_slope < 0.0
        and values.rsi_signal < 60.0
    )
    if short_signal:
        return OrderSide.SELL
    return None


class _Ema:
    """Compute an EMA with the recursive initialization used by Pine series."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value = 0.0
        self.count = 0

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def update(self, value: float) -> None:
        if self.count == 0:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        self.count += 1

    def reset(self) -> None:
        self.value = 0.0
        self.count = 0


class _Sma:
    """Maintain a fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.values.maxlen

    def update(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _Rsi:
    """Compute Pine-compatible RSI from Wilder averages of price changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.gains) >= self.period

    def update(self, close: float) -> None:
        if self.previous is None:
            self.previous = close
            return
        change = close - self.previous
        self.previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if len(self.gains) < self.period:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) == self.period:
                self.average_gain = sum(self.gains) / self.period
                self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.initialized:
            if self.average_loss == 0.0:
                self.value = 100.0
            else:
                relative_strength = self.average_gain / self.average_loss
                self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0


class _SignalEngine:
    """Calculate only the indicator series that affect FMZ orders."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int, adx_length: int) -> None:
        self.ema5 = _Ema(5)
        self.ema13 = _Ema(13)
        self.macd_fast = _Ema(12)
        self.macd_slow = _Ema(26)
        self.macd_signal = _Ema(9)
        self.slope_fast = _Ema(fast_length)
        self.slope_slow = _Ema(slow_length)
        self.slope_signal_length = signal_length
        self.previous_slope_macd: float | None = None
        self.rsi = _Rsi(5)
        self.rsi_signal = _Sma(9)
        self.tr_ema = _Ema(adx_length)
        self.plus_dm_ema = _Ema(adx_length)
        self.minus_dm_ema = _Ema(adx_length)
        self.adx_ema = _Ema(adx_length)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.macd_slope = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.ema13.initialized
            and self.macd_signal.initialized
            and self.previous_slope_macd is not None
            and self.rsi_signal.initialized
            and self.adx_ema.initialized
        )

    def update(self, high: float, low: float, close: float) -> None:
        self.ema5.update(close)
        self.ema13.update(close)

        self.macd_fast.update(close)
        self.macd_slow.update(close)
        self.macd_signal.update(self.macd_fast.value - self.macd_slow.value)

        self.slope_fast.update(close)
        self.slope_slow.update(close)
        slope_macd = self.slope_fast.value - self.slope_slow.value
        if self.previous_slope_macd is not None:
            self.macd_slope = slope_macd - self.previous_slope_macd
        self.previous_slope_macd = slope_macd

        self.rsi.update(close)
        if self.rsi.initialized:
            self.rsi_signal.update(self.rsi.value)

        if self.previous_high is None or self.previous_low is None or self.previous_close is None:
            true_range = high - low
            plus_dm = 0.0
            minus_dm = 0.0
        else:
            up = high - self.previous_high
            down = self.previous_low - low
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        self.tr_ema.update(true_range)
        self.plus_dm_ema.update(plus_dm)
        self.minus_dm_ema.update(minus_dm)
        if self.tr_ema.value > 0.0:
            plus_di = 100.0 * self.plus_dm_ema.value / self.tr_ema.value
            minus_di = 100.0 * self.minus_dm_ema.value / self.tr_ema.value
            denominator = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / denominator if denominator > 0.0 else 0.0
            self.adx_ema.update(dx)

        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

    def values(self) -> SignalValues:
        """Return the current order-driving values after initialization."""
        return SignalValues(
            ema_fast=self.ema5.value,
            ema_slow=self.ema13.value,
            macd_line=self.macd_fast.value - self.macd_slow.value,
            macd_signal=self.macd_signal.value,
            macd_slope=self.macd_slope,
            adx=self.adx_ema.value,
            rsi_signal=self.rsi_signal.value,
        )

    def reset(self) -> None:
        for indicator in (
            self.ema5,
            self.ema13,
            self.macd_fast,
            self.macd_slow,
            self.macd_signal,
            self.slope_fast,
            self.slope_slow,
            self.rsi,
            self.rsi_signal,
            self.tr_ema,
            self.plus_dm_ema,
            self.minus_dm_ema,
            self.adx_ema,
        ):
            indicator.reset()
        self.previous_slope_macd = None
        self.previous_high = None
        self.previous_low = None
        self.previous_close = None
        self.macd_slope = 0.0


STRATEGY_SLUG = "momentum-breakout-intraday-trading-strategy"


class MomentumBreakoutIntradayTradingStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable numeric FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    stochastic_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    source: SourceName = "close"
    overbought: float = 80.0
    oversold: float = 20.0
    atr_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    stop_loss_distance: PositiveFloat = 0.3
    take_profit_distance: PositiveFloat = 0.3
    min_bars_between_trades: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class MomentumBreakoutIntradayTradingStrategy(Strategy):
    """Migrate the executable bar behavior of FMZ strategy 440680.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed 1-unit order is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps 1 HYPE at the benchmark-window median close at leverage 10).
    Entries open only from flat; the source closes every open position reduce-only on
    the next evaluation. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending; no entry on that path. A position without a strategy position record (for
    example after a restart) is closed.
    """

    def __init__(self, config: MomentumBreakoutIntradayTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("The fast MACD length must be less than the slow length")
        if config.oversold >= config.overbought:
            raise ValueError("The oversold level must be below the overbought level")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_distance < 0.01 or config.take_profit_distance < 0.01:
            raise ValueError("stop_loss_distance and take_profit_distance must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signals = _SignalEngine(
            config.fast_length,
            config.slow_length,
            config.signal_length,
            config.adx_length,
        )
        self.bar_index = 0
        self.last_long_entry: int | None = None
        self.last_short_entry: int | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._update_signals(bar)
        self.bar_index += 1
        if self._risk_exit(bar):
            return
        if not self.signals.initialized or self._has_pending():
            return

        # The FMZ source closes every open position on the next strategy evaluation.
        if self._is_in_position():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = entry_direction(self.signals.values())
        if side is None or not self._cooldown_elapsed(side):
            return
        self._enter(side, bar.close.as_double())
        if side == OrderSide.BUY:
            self.last_long_entry = self.bar_index
        else:
            self.last_short_entry = self.bar_index

    def _update_signals(self, bar: Bar) -> None:
        self.signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _cooldown_elapsed(self, side: OrderSide) -> bool:
        last_entry = self.last_long_entry if side == OrderSide.BUY else self.last_short_entry
        return last_entry is None or self.bar_index - last_entry > self.config.min_bars_between_trades

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self.bar_index = 0
        self.last_long_entry = None
        self.last_short_entry = None
        self._exit_pending = False
        self._deferred_entry = None

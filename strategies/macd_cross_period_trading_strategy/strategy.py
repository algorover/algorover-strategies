from __future__ import annotations

from collections import deque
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-cross-period-trading-strategy"


def crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return the Pine-style crossover result for two completed bars."""
    return left > right and previous_left <= previous_right


def entry_requested(
    *,
    macd_cross: bool,
    mfi_cross: bool,
    upward_trend: bool,
    rsi_value: float,
    rsi_limit: float,
    close: float,
    trend_value: float,
    atr: float,
    min_atr: float,
) -> bool:
    """Return whether all FMZ long-entry conditions pass on a completed bar."""
    momentum_signal = macd_cross or (mfi_cross and upward_trend)
    return (
        upward_trend
        and momentum_signal
        and rsi_value < rsi_limit
        and close > trend_value
        and atr > min_atr
    )


def stop_requested(
    *,
    close: float,
    entry_high: float,
    entry_price: float,
    atr: float,
    atr_multiplier: float,
    fixed_stop_loss_pct: float,
) -> bool:
    """Return whether either FMZ close-based long stop has been breached."""
    atr_stop = entry_high - atr_multiplier * atr
    fixed_stop = entry_price * (1.0 - fixed_stop_loss_pct / 100.0)
    return close < atr_stop or close < fixed_stop


class _MovingAverage:
    """Reproduce the source EMA seed and its optional rolling SMA variant."""

    def __init__(self, period: int, *, simple: bool = False) -> None:
        self.period = period
        self.simple = simple
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if self.simple:
            if len(self.values) == self.period:
                self.value = sum(self.values) / self.period
                self.initialized = True
            return
        if not self.initialized:
            self.value = value
            self.initialized = True
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0
        self.initialized = False


class _WilderAverage:
    """Track a Wilder moving average seeded with the first raw value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if not self.initialized:
            self.value = value
            self.initialized = True
            return
        self.value += (value - self.value) / self.period

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False


class _MoneyFlowIndex:
    """Calculate the source rolling positive and negative money-flow ratio."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.positive: deque[float] = deque(maxlen=period)
        self.negative: deque[float] = deque(maxlen=period)
        self.previous_typical: float | None = None
        self.value = 50.0
        self.initialized = False

    def update_raw(self, typical: float, volume: float) -> None:
        if self.previous_typical is None:
            positive = 0.0
            negative = 0.0
        elif typical > self.previous_typical:
            positive = volume * typical
            negative = 0.0
        elif typical < self.previous_typical:
            positive = 0.0
            negative = volume * typical
        else:
            positive = 0.0
            negative = 0.0
        self.previous_typical = typical
        self.positive.append(positive)
        self.negative.append(negative)
        if len(self.positive) < self.period:
            return
        positive_sum = sum(self.positive)
        negative_sum = sum(self.negative)
        if negative_sum == 0.0:
            self.value = 100.0 if positive_sum > 0.0 else 50.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + positive_sum / negative_sum)
        self.initialized = True

    def reset(self) -> None:
        self.positive.clear()
        self.negative.clear()
        self.previous_typical = None
        self.value = 50.0
        self.initialized = False


class _WilderRsi:
    """Calculate RSI with Pine-compatible Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.previous: float | None = None
        self.value = 50.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if self.previous is None:
            self.previous = value
            return
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
            self.initialized = True
        else:
            self.average_gain += (gain - self.average_gain) / self.period
            self.average_loss += (loss - self.average_loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 50.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self.average_gain / self.average_loss)

    def reset(self) -> None:
        self.gains.clear()
        self.losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.previous = None
        self.value = 50.0
        self.initialized = False


class MacdCrossPeriodTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ five-minute MACD and MFI long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 19
    fast_length: PositiveInt = 7
    slow_length: PositiveInt = 23
    signal_length: PositiveInt = 10
    simple_oscillator: bool = False
    simple_signal: bool = False
    mfi_length: PositiveInt = 15
    mfi_lower: float = 12.0
    mfi_upper: float = 80.0
    enable_trailing: bool = True
    take_profit_pct: PositiveFloat = 4.0
    trailing_deviation_pct: PositiveFloat = 0.5
    fixed_stop_loss_pct: PositiveFloat = 8.0
    use_trend_filter: bool = False
    trend_length: PositiveInt = 3
    use_rsi_filter: bool = False
    rsi_length: PositiveInt = 34
    rsi_buy_below: float = 50.0
    min_atr: float = 0.0
    atr_period: PositiveInt = 40
    atr_multiplier: PositiveFloat = 2.0
    secondary_trailing_pct: PositiveFloat = 1.3
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0147


class MacdCrossPeriodTradingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 426493.

    Managed runtime contract (Strategy Refactor V3): the legacy ``fixed_quantity`` is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot.
    Every long exit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; no entry on that path. After a restart an open long without entry
    state rebuilds the fixed stop from the actual average entry price; an unexpected short
    or a net position without a strategy position record is closed through the latch.
    """

    def __init__(self, config: MacdCrossPeriodTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if not 0.0 <= config.mfi_lower <= 50.0:
            raise ValueError("MFI lower threshold must be between zero and fifty")
        if not 50.0 <= config.mfi_upper <= 100.0:
            raise ValueError("MFI upper threshold must be between fifty and one hundred")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.fixed_stop_loss_pct < 100.0:
            raise ValueError("fixed_stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.atr_multiplier < 100.0:
            raise ValueError("atr_multiplier must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.fast = _MovingAverage(config.fast_length, simple=config.simple_oscillator)
        self.slow = _MovingAverage(config.slow_length, simple=config.simple_oscillator)
        self.signal = _MovingAverage(config.signal_length, simple=config.simple_signal)
        self.ribbon_ema = _MovingAverage(config.ribbon_period)
        self.ribbon_sma = _MovingAverage(config.ribbon_period, simple=True)
        self.trend_ema = _MovingAverage(config.trend_length)
        self.mfi = _MoneyFlowIndex(config.mfi_length)
        self.rsi = _WilderRsi(config.rsi_length)
        self.atr = _WilderAverage(config.atr_period)
        self.previous_close: float | None = None
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.previous_mfi: float | None = None
        self.entry_high: float | None = None
        self.entry_price: float | None = None
        self.trailing_peak: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if self._risk_exit():
            # Keep indicators current while the exit latch is active; no entry on this path.
            self._process_bar(bar, trade=False)
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        typical = (high + low + close) / 3.0
        volume = bar.volume.as_double()
        previous_close = self.previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        self.ribbon_ema.update_raw(close)
        self.ribbon_sma.update_raw(close)
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self.trend_ema.update_raw(close)
        self.mfi.update_raw(typical, volume)
        self.rsi.update_raw(close)
        self.atr.update_raw(true_range)
        self.previous_close = close
        if not self._indicators_ready():
            return

        macd = self.fast.value - self.slow.value
        self.signal.update_raw(macd)
        if not self.signal.initialized:
            return

        prior_macd = self.previous_macd
        prior_signal = self.previous_signal
        prior_mfi = self.previous_mfi
        self.previous_macd = macd
        self.previous_signal = self.signal.value
        self.previous_mfi = self.mfi.value
        if prior_macd is None or prior_signal is None or prior_mfi is None or not trade:
            return
        if self._has_pending_orders():
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            self._manage_long(close=close, high=high, low=low)
            return

        rsi_limit = self.config.rsi_buy_below if self.config.use_rsi_filter else 100.0
        trend_value = self.trend_ema.value if self.config.use_trend_filter else 0.0
        signal_requested = entry_requested(
            macd_cross=crossed_above(prior_macd, prior_signal, macd, self.signal.value),
            mfi_cross=crossed_above(prior_mfi, self.config.mfi_lower, self.mfi.value, self.config.mfi_lower),
            upward_trend=self.ribbon_sma.value < self.ribbon_ema.value,
            rsi_value=self.rsi.value,
            rsi_limit=rsi_limit,
            close=close,
            trend_value=trend_value,
            atr=self.atr.value,
            min_atr=self.config.min_atr,
        )
        if signal_requested:
            self._enter_long(entry_high=high, entry_price=close)

    def _indicators_ready(self) -> bool:
        return (
            self.ribbon_ema.initialized
            and self.ribbon_sma.initialized
            and self.fast.initialized
            and self.slow.initialized
            and self.trend_ema.initialized
            and self.mfi.initialized
            and self.rsi.initialized
            and self.atr.initialized
        )

    def _manage_long(self, *, close: float, high: float, low: float) -> None:
        if self.entry_high is None or self.entry_price is None:
            # Restart recovery: anchor the fixed stop to the actual average entry price.
            positions = self._open_positions()
            average = float(positions[0].avg_px_open) if positions else 0.0
            self.entry_high = high
            self.entry_price = average if average > 0.0 else close
        if stop_requested(
            close=close,
            entry_high=self.entry_high,
            entry_price=self.entry_price,
            atr=self.atr.value,
            atr_multiplier=self.config.atr_multiplier,
            fixed_stop_loss_pct=self.config.fixed_stop_loss_pct,
        ):
            self._exit_long()
            return

        take_profit_price = self.entry_price * (1.0 + self.config.take_profit_pct / 100.0)
        if not self.config.enable_trailing:
            if high >= take_profit_price:
                self._exit_long()
            return
        if self.trailing_peak is None:
            if close > take_profit_price:
                self.trailing_peak = high
            return

        primary_offset = take_profit_price * self.config.trailing_deviation_pct / 100.0
        secondary_offset = self.entry_high * self.config.secondary_trailing_pct / 100.0
        active_stop = self.trailing_peak - min(primary_offset, secondary_offset)
        if low <= active_stop:
            self._exit_long()
            return
        self.trailing_peak = max(self.trailing_peak, high)

    def _enter_long(self, *, entry_high: float, entry_price: float) -> None:
        quantity = self._quantity(entry_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.entry_high = entry_high
        self.entry_price = entry_price
        self.trailing_peak = None
        self.submit_order(order)

    def _exit_long(self) -> None:
        self._latch_exit(True)
        self.entry_high = None
        self.entry_price = None
        self.trailing_peak = None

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

    def _risk_exit(self) -> bool:
        """Close positions the long-only logic cannot manage and run the exit latch.

        Returns True while the exit is still in progress.
        """
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        unmanaged = in_position and (not is_long or not self._open_positions())
        if self._exit_pending or unmanaged:
            return self._latch_exit(in_position)
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.ribbon_ema.reset()
        self.ribbon_sma.reset()
        self.trend_ema.reset()
        self.mfi.reset()
        self.rsi.reset()
        self.atr.reset()
        self.previous_close = None
        self.previous_macd = None
        self.previous_signal = None
        self.previous_mfi = None
        self.entry_high = None
        self.entry_price = None
        self.trailing_peak = None
        self._exit_pending = False
        self._deferred_entry = None

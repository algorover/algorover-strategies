from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()


class _Ema:
    """Pine-compatible EMA seeded by the first full simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _Sma(period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self.seed.update(value)
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class _Rsi:
    """Wilder RSI with an initial simple average of price changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        previous = self.previous_close
        self.previous_close = close
        if previous is None:
            return None
        gain = max(close - previous, 0.0)
        loss = max(previous - close, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            return 100.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = None
        self.average_loss = None


@dataclass(frozen=True)
class _Signal:
    color: str
    previous_color: str | None
    adr: float

    @property
    def long_entry(self) -> bool:
        return self.color == "green" and self.previous_color != "green"

    @property
    def short_entry(self) -> bool:
        return self.color == "red" and self.previous_color != "red"


class _PowerXIndicators:
    """Return completed-bar color and ADR after every indicator is ready."""

    def __init__(self) -> None:
        self.highs: deque[float] = deque(maxlen=14)
        self.lows: deque[float] = deque(maxlen=14)
        self.rsi = _Rsi(7)
        self.stoch_sma_1 = _Sma(3)
        self.stoch_sma_2 = _Sma(3)
        self.fast_ema = _Ema(12)
        self.slow_ema = _Ema(26)
        self.signal_ema = _Ema(9)
        self.high_sma = _Sma(7)
        self.low_sma = _Sma(7)
        self.previous_color: str | None = None

    def update(self, high: float, low: float, close: float) -> _Signal | None:
        self.highs.append(high)
        self.lows.append(low)
        rsi = self.rsi.update(close)
        raw_stoch = self._stochastic(close)
        stoch_1 = None if raw_stoch is None else self.stoch_sma_1.update(raw_stoch)
        stoch = None if stoch_1 is None else self.stoch_sma_2.update(stoch_1)
        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        macd = None if fast is None or slow is None else fast - slow
        macd_signal = None if macd is None else self.signal_ema.update(macd)
        histogram = None if macd is None or macd_signal is None else macd - macd_signal
        average_high = self.high_sma.update(high)
        average_low = self.low_sma.update(low)
        adr = None if average_high is None or average_low is None else average_high - average_low
        if rsi is None or stoch is None or histogram is None or adr is None:
            return None
        if rsi > 50.0 and stoch > 50.0 and histogram > 0.0:
            color = "green"
        elif rsi < 50.0 and stoch < 50.0 and histogram < 0.0:
            color = "red"
        else:
            color = "black"
        signal = _Signal(color=color, previous_color=self.previous_color, adr=adr)
        self.previous_color = color
        return signal

    def _stochastic(self, close: float) -> float | None:
        if len(self.highs) < 14 or len(self.lows) < 14:
            return None
        highest = max(self.highs)
        lowest = min(self.lows)
        if highest == lowest:
            return 50.0
        return 100.0 * (close - lowest) / (highest - lowest)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.rsi.reset()
        self.stoch_sma_1.reset()
        self.stoch_sma_2.reset()
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.high_sma.reset()
        self.low_sma.reset()
        self.previous_color = None


STRATEGY_SLUG = "powerx-momentum-reversal"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")


class PowerXMomentumReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_longs: bool = True
    allow_shorts: bool = True
    stop_loss_multiple: PositiveFloat = 1.5
    profit_target_multiple: PositiveFloat = 3.0
    entry_offset: PositiveFloat = 0.01
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001503
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0018


class PowerXMomentumReversal(Strategy):
    """PowerX momentum reversal strategy ported from FMZ strategy 428631.

    Signals use completed 2-hour bars. Entry stop-limit orders sit one cent
    beyond the signal bar, while fixed ADR brackets remain anchored to that
    signal bar exactly as in the Pine source.

    Opening stop-limit orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (resting entries count as reserved
    exposure). The legacy fixed 1 SOL order maps to ``order_fraction`` 0.001503 at
    leverage 1 (1 x median daily SOLUSDT close 75.13 over the benchmark window /
    50,000); the optional source risk-percent money-management mode (off in the source
    defaults) is removed. The fixed ADR stop/target is the loss exit, checked on
    completed bars; hits close reduce-only through a latch (cancel open orders, keep
    closing) until flat with nothing pending. A position without bracket state (for
    example after a restart) cannot rebuild the ADR stop and is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, money-management mode
    removed, bracket exit latch and unprotected-position close.
    """

    def __init__(self, config: PowerXMomentumReversalConfig) -> None:
        super().__init__(config)
        if config.stop_loss_multiple < 0.1:
            raise ValueError("stop_loss_multiple must be at least 0.1")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicators = _PowerXIndicators()
        self._pending_side: OrderSide | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._stop_price <= 0.0 or self._brackets_hit(high, low, is_long)
        )
        if self._exit_pending or exit_hit:
            # Bracket hit, or a position without bracket state (e.g. after a restart).
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None:
            return

        if signal.color != "green":
            self._cancel_entry(OrderSide.BUY)
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
        if signal.long_entry and self.config.allow_longs and not is_long and not self._has_pending():
            entry = high + float(self.config.entry_offset)
            self._set_brackets(
                high - float(self.config.stop_loss_multiple) * signal.adr,
                high + float(self.config.profit_target_multiple) * signal.adr,
            )
            self._submit_entry(OrderSide.BUY, entry)

        if signal.color != "red":
            self._cancel_entry(OrderSide.SELL)
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_short = False
        if signal.short_entry and self.config.allow_shorts and not is_short and not self._has_pending():
            entry = low - float(self.config.entry_offset)
            self._set_brackets(
                low + float(self.config.stop_loss_multiple) * signal.adr,
                low - float(self.config.profit_target_multiple) * signal.adr,
            )
            self._submit_entry(OrderSide.SELL, entry)

    def _advance(self, bar: Bar) -> _Signal | None:
        return self._indicators.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _submit_entry(self, side: OrderSide, entry: float) -> None:
        quantity = self._qty(entry)
        if quantity is None:
            self._clear_brackets()
            return
        price = self.instrument.make_price(entry)  # type: ignore[union-attr]
        order = self.order_factory.stop_limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
            trigger_price=price,
        )
        self.submit_order(order)
        self._pending_side = side

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_side = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _cancel_entry(self, side: OrderSide) -> None:
        if self._pending_side != side:
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._pending_side = None
        self._clear_brackets()

    def _has_pending(self) -> bool:
        pending = bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )
        if not pending:
            self._pending_side = None
        return pending

    def _set_brackets(self, stop: float, take_profit: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _brackets_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._indicators.reset()
        self._pending_side = None
        self._clear_brackets()

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-golden-cross-trading-strategy"


class DualEmaGoldenCrossTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 8
    ema_long_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    atr_normalization_length: PositiveInt = 20
    bull_atr_threshold: PositiveFloat = 0.2
    bear_atr_threshold: PositiveFloat = 0.5
    adx_rma_length: PositiveInt = 14
    adx_high_level: PositiveFloat = 30.0
    strength_ema_length: PositiveInt = 50
    strong_stop_loss_pct: PositiveFloat = 3.0
    strong_take_profit_pct: PositiveFloat = 6.0
    weak_stop_loss_pct: PositiveFloat = 4.0
    weak_take_profit_pct: PositiveFloat = 8.0
    volume_sma_length: PositiveInt = 14
    volume_multiplier: PositiveFloat = 1.5
    supertrend_factor: PositiveFloat = 4.0
    supertrend_atr_length: PositiveInt = 14
    minimum_holding_bars: PositiveInt = 3
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


@dataclass(frozen=True)
class _SignalSnapshot:
    buy: bool
    sell: bool
    volume_high: bool
    stop_loss_pct: float
    take_profit_pct: float


class _Ema:
    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Rma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._length:
                self.value = sum(self._seed) / self._length
        else:
            self.value = ((self._length - 1.0) * self.value + value) / self._length
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Supertrend:
    """Compute TradingView-compatible bands and return -1 for bull, 1 for bear."""

    def __init__(self, factor: float, atr_length: int) -> None:
        self._factor = factor
        self._atr = _Rma(atr_length)
        self._previous_close: float | None = None
        self._upper: float | None = None
        self._lower: float | None = None
        self._supertrend: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> int:
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self._atr.update(true_range)
        self._previous_close = close
        if atr is None:
            return self.direction

        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self._factor * atr
        basic_lower = midpoint - self._factor * atr
        previous_upper = self._upper
        previous_lower = self._lower
        previous_supertrend = self._supertrend

        if previous_upper is None or previous_lower is None or previous_close is None:
            upper = basic_upper
            lower = basic_lower
        else:
            upper = (
                basic_upper
                if basic_upper < previous_upper or previous_close > previous_upper
                else previous_upper
            )
            lower = (
                basic_lower
                if basic_lower > previous_lower or previous_close < previous_lower
                else previous_lower
            )

        if previous_supertrend is None or previous_upper is None:
            direction = 1
        elif previous_supertrend == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1

        self._upper = upper
        self._lower = lower
        self.direction = direction
        self._supertrend = lower if direction == -1 else upper
        return direction

    def reset(self) -> None:
        self._atr.reset()
        self._previous_close = None
        self._upper = None
        self._lower = None
        self._supertrend = None
        self.direction = 1


class DualEmaGoldenCrossTradingStrategy(Strategy):
    """Long-only dual EMA crossover with the source ATR, trend, and exit filters.

    The source labels an RMA of close as ADX. This implementation intentionally
    preserves that formula instead of substituting a conventional ADX indicator.
    Percent exits remain anchored to the signal close while their 3/6 or 4/8
    regime follows the current close relative to EMA(50), matching the source.

    Strategy Refactor V3 replaces the source fixed one-unit ``order_quantity``
    with managed ``order_fraction`` sizing through the shared capital-fraction
    decision and the Runtime exposure snapshot. The source percent bracket is the
    loss exit: a touch (or a long position without an active bracket) cancels
    open orders and closes reduce-only through a persistent latch until the
    account is flat with no pending orders; no entry is submitted on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DualEmaGoldenCrossTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        stops = (config.strong_stop_loss_pct, config.weak_stop_loss_pct)
        if not all(0.1 <= stop < 100 for stop in stops):
            raise ValueError("stop loss percents must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = _Ema(int(config.ema_short_length))
        self._ema_long = _Ema(int(config.ema_long_length))
        self._strength_ema = _Ema(int(config.strength_ema_length))
        self._atr = _Rma(int(config.atr_length))
        self._close_rma = _Rma(int(config.adx_rma_length))
        self._supertrend = _Supertrend(
            float(config.supertrend_factor),
            int(config.supertrend_atr_length),
        )
        self._atr_history: deque[float] = deque(maxlen=int(config.atr_normalization_length))
        self._volume_history: deque[float] = deque(maxlen=int(config.volume_sma_length))
        self._previous_close: float | None = None
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._position_price: float | None = None
        self._bars_since_buy = 0
        self._has_bought = False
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
            self._advance(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
                volume=data.volume.as_double(),
                trade=False,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            self._latch_exit(is_long)

        # Existing exit orders are represented by checking the prior bar's levels.
        # A long position without an active bracket is closed rather than held unprotected.
        if is_long and not self._exit_pending and (
            self._stop_price <= 0.0 or self._bracket_hit(high=high, low=low)
        ):
            self._latch_exit(True)
            self._clear_position_state()
            is_long = False

        signal = self._advance(
            high=high,
            low=low,
            close=close,
            volume=bar.volume.as_double(),
            trade=True,
        )

        if signal.buy:
            self._position_price = close
            self._has_bought = True
            self._bars_since_buy = 0
            if not is_long and not self._exit_pending and not self._has_pending():
                self._enter_long(close)

        if self._has_bought:
            self._bars_since_buy += 1

        final_sell = (
            signal.sell
            and self._has_bought
            and self._bars_since_buy >= int(self.config.minimum_holding_bars)
            and signal.volume_high
        )
        if final_sell:
            if is_long and not self._exit_pending:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_position_state()
            return

        if self._has_bought and self._position_price is not None:
            self._set_brackets(
                entry=self._position_price,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
            )

    def _advance(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        trade: bool,
    ) -> _SignalSnapshot:
        previous_close = self._previous_close
        previous_short = self._previous_short
        previous_long = self._previous_long

        short = self._ema_short.update(close)
        long = self._ema_long.update(close)
        strength = self._strength_ema.update(close)
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self._atr.update(true_range)
        close_rma = self._close_rma.update(close)
        direction = self._supertrend.update(high, low, close)

        if atr is not None:
            self._atr_history.append(atr)
        self._volume_history.append(volume)

        normalized_atr: float | None = None
        if len(self._atr_history) == int(self.config.atr_normalization_length):
            atr_min = min(self._atr_history)
            atr_max = max(self._atr_history)
            if atr_max > atr_min:
                normalized_atr = (atr - atr_min) / (atr_max - atr_min)

        crossed_above = False
        crossed_below = False
        if previous_short is not None and previous_long is not None:
            crossed_above = previous_short <= previous_long and short > long
            crossed_below = previous_short >= previous_long and short < long

        is_bull = direction < 0
        is_bear = direction > 0
        buy = False
        if trade and normalized_atr is not None:
            buy = (
                is_bull
                and crossed_above
                and normalized_atr > float(self.config.bull_atr_threshold)
            ) or (
                is_bear
                and crossed_above
                and normalized_atr > float(self.config.bear_atr_threshold)
            )

        adx_high = close_rma is not None and close_rma > float(self.config.adx_high_level)
        sell = trade and (is_bull or is_bear) and (crossed_below or adx_high)
        volume_high = False
        if len(self._volume_history) == int(self.config.volume_sma_length):
            volume_sma = sum(self._volume_history) / len(self._volume_history)
            volume_high = volume > volume_sma * float(self.config.volume_multiplier)

        stop_loss_pct, take_profit_pct = self._risk_percents(close=close, strength_ema=strength)
        self._previous_close = close
        self._previous_short = short
        self._previous_long = long
        return _SignalSnapshot(
            buy=buy,
            sell=sell,
            volume_high=volume_high,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )

    def _risk_percents(self, *, close: float, strength_ema: float) -> tuple[float, float]:
        if close / strength_ema - 1.0 > 0.0:
            return (
                float(self.config.strong_stop_loss_pct),
                float(self.config.strong_take_profit_pct),
            )
        return (
            float(self.config.weak_stop_loss_pct),
            float(self.config.weak_take_profit_pct),
        )

    def _set_brackets(
        self,
        *,
        entry: float,
        stop_loss_pct: float,
        take_profit_pct: float,
    ) -> None:
        self._stop_price = entry * (1.0 - stop_loss_pct / 100.0)
        self._take_profit_price = entry * (1.0 + take_profit_pct / 100.0)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_position_state(self) -> None:
        self._position_price = None
        self._bars_since_buy = 0
        self._has_bought = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_short.reset()
        self._ema_long.reset()
        self._strength_ema.reset()
        self._atr.reset()
        self._close_rma.reset()
        self._supertrend.reset()
        self._atr_history.clear()
        self._volume_history.clear()
        self._previous_close = None
        self._previous_short = None
        self._previous_long = None
        self._clear_position_state()
        self._exit_pending = False

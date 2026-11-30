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

STRATEGY_SLUG = "macd-momentum-indicator-backtest-strategy"


class MACDMomentumIndicatorBacktestStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based MACD and RSI reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    rsi_lookback: PositiveInt = 7
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    long_stop_loss_pct: PositiveFloat = 15.0
    short_stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class _SeededEMA:
    """Calculate an EMA after seeding it with a full-period simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _WilderRSI:
    """Calculate Wilder RSI from close-to-close changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous is None:
            self._previous = close
            return None

        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = ((self._average_gain * (self.period - 1)) + gain) / self.period
            self._average_loss = ((self._average_loss * (self.period - 1)) + loss) / self.period

        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - (100.0 / (1.0 + relative_strength))
        return self.value

    def reset(self) -> None:
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


class MACDMomentumIndicatorBacktestStrategy(Strategy):
    """Trade MACD crosses confirmed by earlier RSI threshold reversals.

    The RSI confirmation intentionally excludes the current bar and checks the
    preceding lookback bars, matching the indexed loop in the source strategy.
    Stops use each position's actual average entry price and bar extremes.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1 HYPE mapped to an
    order fraction at the benchmark-window median price). An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The percent
    stop uses the actual average entry (restart-safe; a net position without a strategy
    position record is closed) and latches (cancel open orders, keep closing reduce-only)
    until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    average-entry stop and exit latch.
    """

    def __init__(self, config: MACDMomentumIndicatorBacktestStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= float(pct) < 100.0:
                raise ValueError("stop loss percentages must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._rsi = _WilderRSI(config.rsi_period)
        self._fast_ema = _SeededEMA(config.macd_fast_period)
        self._slow_ema = _SeededEMA(config.macd_slow_period)
        self._signal_ema = _SeededEMA(config.macd_signal_period)
        self._previous_rsi: float | None = None
        self._previous_delta: float | None = None
        self._oversold_crosses: deque[bool] = deque(maxlen=config.rsi_lookback)
        self._overbought_crosses: deque[bool] = deque(maxlen=config.rsi_lookback)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        side = self._update_signal_state(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = False
        if in_position and not self._exit_pending:
            avg = self._avg_entry()
            # A net position without a strategy position record is exited, not held.
            stop_hit = avg <= 0.0 or self._stop_triggered(
                is_long=is_long,
                is_short=is_short,
                entry_price=avg,
                low=bar.low.as_double(),
                high=bar.high.as_double(),
                long_stop_loss_pct=self.config.long_stop_loss_pct,
                short_stop_loss_pct=self.config.short_stop_loss_pct,
            )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if side is None:
            return
        if self._has_pending():
            return

        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long or is_short:
            return
        self._enter(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _update_signal_state(self, close: float) -> OrderSide | None:
        rsi = self._rsi.update(close)
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        delta: float | None = None
        if fast is not None and slow is not None:
            signal = self._signal_ema.update(fast - slow)
            if signal is not None:
                delta = (fast - slow) - signal

        side = self._signal_side(
            previous_delta=self._previous_delta,
            delta=delta,
            oversold_cross_seen=any(self._oversold_crosses),
            overbought_cross_seen=any(self._overbought_crosses),
        )

        crossed_oversold = (
            self._previous_rsi is not None
            and rsi is not None
            and self._previous_rsi <= self.config.rsi_oversold
            and rsi > self.config.rsi_oversold
        )
        crossed_overbought = (
            self._previous_rsi is not None
            and rsi is not None
            and self._previous_rsi >= self.config.rsi_overbought
            and rsi < self.config.rsi_overbought
        )
        self._oversold_crosses.append(crossed_oversold)
        self._overbought_crosses.append(crossed_overbought)
        if rsi is not None:
            self._previous_rsi = rsi
        if delta is not None:
            self._previous_delta = delta
        return side

    @staticmethod
    def _signal_side(
        *,
        previous_delta: float | None,
        delta: float | None,
        oversold_cross_seen: bool,
        overbought_cross_seen: bool,
    ) -> OrderSide | None:
        """Return the entry side for the current MACD delta transition."""

        if previous_delta is None or delta is None:
            return None
        if previous_delta <= 0.0 < delta and oversold_cross_seen:
            return OrderSide.BUY
        if previous_delta >= 0.0 > delta and overbought_cross_seen:
            return OrderSide.SELL
        return None

    @staticmethod
    def _stop_triggered(
        *,
        is_long: bool,
        is_short: bool,
        entry_price: float | None,
        low: float,
        high: float,
        long_stop_loss_pct: float,
        short_stop_loss_pct: float,
    ) -> bool:
        """Return whether the current bar crossed the stop from the average entry.

        Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
        """

        if entry_price is None or entry_price <= 0.0:
            return False
        if is_long:
            return low * 100.0 <= entry_price * (100.0 - long_stop_loss_pct)
        if is_short:
            return high * 100.0 >= entry_price * (100.0 + short_stop_loss_pct)
        return False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema.reset()
        self._previous_rsi = None
        self._previous_delta = None
        self._oversold_crosses.clear()
        self._overbought_crosses.clear()
        self._exit_pending = False
        self._deferred_entry = None

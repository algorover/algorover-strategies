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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "momentum-tracking-mean-reversion-strategy"
MIN_STOP_LOSS_PCT = 0.1


class _WilderRsi:
    """Calculate Pine v3 RSI with Wilder moving-average initialization."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain = 0.0
        self._average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return
        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
            self.initialized = True
        else:
            weight = self.period - 1
            self._average_gain = (weight * self._average_gain + gain) / self.period
            self._average_loss = (weight * self._average_loss + loss) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 0.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            ratio = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)


class _PineEma:
    """Calculate an EMA seeded with the first period's simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> None:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return
            self.value = sum(self._seed) / self.period
            self.initialized = True
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value


class _SourceSignalState:
    """Hold the bar-level state used by the enabled FMZ default signals."""

    def __init__(
        self,
        *,
        rsi_period: int,
        rsi_oversold: float,
        stoch_period: int,
        stoch_oversold: float,
        sell_fast_period: int,
        sell_slow_period: int,
    ) -> None:
        self._rsi = _WilderRsi(rsi_period)
        self._rsi_oversold = rsi_oversold
        self._stoch_period = stoch_period
        self._stoch_oversold = stoch_oversold
        self._highs: deque[float] = deque(maxlen=stoch_period)
        self._lows: deque[float] = deque(maxlen=stoch_period)
        self._sell_fast = _PineEma(sell_fast_period)
        self._sell_slow = _PineEma(sell_slow_period)
        self._previous_sell = False

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Return ``(buy_level, sell_rising_edge)`` for one confirmed bar."""
        self._rsi.update(close)
        self._highs.append(high)
        self._lows.append(low)
        self._sell_fast.update(close)
        self._sell_slow.update(close)

        buy = False
        if self._rsi.initialized and len(self._highs) == self._stoch_period:
            highest = max(self._highs)
            lowest = min(self._lows)
            denominator = highest - lowest
            stochastic = 0.0 if denominator == 0.0 else 100.0 * (close - lowest) / denominator
            buy = self._rsi.value < self._rsi_oversold and stochastic < self._stoch_oversold

        sell = (
            self._sell_fast.initialized
            and self._sell_slow.initialized
            and self._sell_fast.value < self._sell_slow.value
        )
        sell_edge = sell and not self._previous_sell
        self._previous_sell = sell
        return buy, sell_edge


def _exit_reason(
    *,
    entry_price: float,
    highest_price: float,
    high: float,
    low: float,
    take_profit_pct: float,
    trailing_profit_pct: float,
    stop_loss_pct: float,
) -> str | None:
    """Return the FMZ long exit reason for a completed bar, if any."""
    updated_highest = max(highest_price, high)
    profit_armed = updated_highest >= entry_price * (1.0 + take_profit_pct / 100.0)
    profit_retraced = low <= updated_highest * (1.0 - trailing_profit_pct / 100.0)
    if profit_armed and profit_retraced:
        return "take_profit"
    # Scaled by 100 so an exact boundary touch is not lost to float rounding.
    if low * 100.0 <= entry_price * (100.0 - stop_loss_pct):
        return "stop_loss"
    return None


class MomentumTrackingMeanReversionStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 2
    rsi_oversold: PositiveFloat = 12.0
    stoch_period: PositiveInt = 12
    stoch_oversold: PositiveFloat = 10.0
    sell_fast_period: PositiveInt = 10
    sell_slow_period: PositiveInt = 20
    take_profit_pct: PositiveFloat = 1.0
    trailing_profit_pct: float = 0.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class MomentumTrackingMeanReversionStrategy(Strategy):
    """Long-only RSI/stochastic reversal strategy with EMA-cross exits.

    This ports the enabled defaults from FMZ strategy 435880 on confirmed one-hour
    bars. The source's Bollinger option is ineffective because its condition is
    accidentally gated by the disabled stochastic-RSI switch, so it is preserved
    as an always-true condition rather than introduced as an extra filter.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. Take-profit, trailing and
    stop-loss levels are measured from the actual average entry (``avg_px_open``),
    so they are rebuilt after a restart; a net position without a strategy
    position record is closed rather than held unprotected. Exits latch: cancel
    open orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, average-entry
    protective levels and exit latch.
    """

    def __init__(self, config: MomentumTrackingMeanReversionStrategyConfig) -> None:
        super().__init__(config)
        if config.trailing_profit_pct < 0.0:
            raise ValueError("trailing_profit_pct must be >= 0")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = self._new_signal_state()
        self._highest_price: float | None = None
        self._exit_pending = False

    def _new_signal_state(self) -> _SourceSignalState:
        return _SourceSignalState(
            rsi_period=int(self.config.rsi_period),
            rsi_oversold=float(self.config.rsi_oversold),
            stoch_period=int(self.config.stoch_period),
            stoch_oversold=float(self.config.stoch_oversold),
            sell_fast_period=int(self.config.sell_fast_period),
            sell_slow_period=int(self.config.sell_slow_period),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell_edge = self._update_signals(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        exit_now = False
        if in_position and not self._exit_pending:
            entry_price = self._avg_entry()
            if entry_price <= 0.0:
                # Net position without a strategy position record: do not hold it unprotected.
                exit_now = True
            else:
                high = bar.high.as_double()
                if self._highest_price is None:
                    # Restart without recorded state: rebuild from the actual average entry.
                    self._highest_price = entry_price
                self._highest_price = max(self._highest_price, high)
                risk_exit = _exit_reason(
                    entry_price=entry_price,
                    highest_price=self._highest_price,
                    high=high,
                    low=bar.low.as_double(),
                    take_profit_pct=float(self.config.take_profit_pct),
                    trailing_profit_pct=float(self.config.trailing_profit_pct),
                    stop_loss_pct=float(self.config.stop_loss_pct),
                )
                exit_now = risk_exit is not None or sell_edge
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or self._has_pending():
            return
        self._highest_price = None
        if buy:
            self._submit_entry(bar)

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _submit_entry(self, bar: Bar) -> None:
        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        self._highest_price = bar.high.as_double()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = self._new_signal_state()
        self._highest_price = None
        self._exit_pending = False

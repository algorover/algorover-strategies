from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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

STRATEGY_SLUG = "low-high-trend-strategy"


class LowHighTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lowest_close_lookback: PositiveInt = 20
    highest_close_lookback: PositiveInt = 10
    use_take_profit: bool = True
    take_profit_pct: PositiveFloat = 8.0
    use_ema_filter: bool = True
    ema_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 210
    initial_capital: PositiveFloat = 25000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 0.55
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.66


@dataclass(frozen=True)
class _Signals:
    enter_long: bool
    exit_long: bool


class _SignalEngine:
    """Evaluate Pine-compatible close crossovers against prior-bar levels."""

    def __init__(
        self,
        *,
        lowest_close_lookback: int,
        highest_close_lookback: int,
        use_take_profit: bool,
        take_profit_pct: float,
        use_ema_filter: bool,
        ema_length: int,
    ) -> None:
        self.lowest_close_lookback = lowest_close_lookback
        self.highest_close_lookback = highest_close_lookback
        self.use_take_profit = use_take_profit
        self.take_profit_pct = take_profit_pct
        self.use_ema_filter = use_ema_filter
        self.ema_length = ema_length
        history_size = max(lowest_close_lookback, highest_close_lookback) + 1
        self.closes: deque[float] = deque(maxlen=history_size)
        self.ema: float | None = None

    def advance(self, close: float, entry_price: float | None) -> _Signals | None:
        """Consume one close and return signals once both channel series exist."""
        alpha = 2.0 / (self.ema_length + 1.0)
        self.ema = close if self.ema is None else alpha * close + (1.0 - alpha) * self.ema

        required = max(self.lowest_close_lookback, self.highest_close_lookback) + 1
        if len(self.closes) < required:
            self.closes.append(close)
            return None

        history = list(self.closes)
        previous_close = history[-1]
        current_low = min(history[-self.lowest_close_lookback :])
        previous_low = min(history[-self.lowest_close_lookback - 1 : -1])
        current_high = max(history[-self.highest_close_lookback :])
        previous_high = max(history[-self.highest_close_lookback - 1 : -1])

        crossed_above_low = close > current_low and previous_close <= previous_low
        trend_is_long = self.ema is not None and close > self.ema
        enter_long = crossed_above_low and (not self.use_ema_filter or trend_is_long)

        if self.use_take_profit:
            if entry_price is None:
                exit_long = False
            else:
                threshold = entry_price * (1.0 + 0.01 * self.take_profit_pct)
                exit_long = close > threshold and previous_close <= threshold
        else:
            exit_long = close < current_high and previous_close >= previous_high

        self.closes.append(close)
        return _Signals(enter_long=enter_long, exit_long=exit_long)

    def reset(self) -> None:
        self.closes.clear()
        self.ema = None


class LowHighTrendStrategy(Strategy):
    """Long-only prior-close channel crossover strategy from FMZ 432972.

    The source uses daily bars, prior-bar lowest/highest close channels, an
    optional EMA entry filter, and either a take-profit crossover or a highest
    channel crossunder. Its date inputs are intentionally inactive because the
    Pine source assigns the date-range condition to ``true``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The take-profit threshold and the
    added V3 ``stop_loss_pct`` loss exit are read every bar from the actual average
    entry price of the cached position (restart-safe). A stop breach, or a net position
    without a strategy position record, cancels open orders and closes reduce-only
    through a persistent latch until actually flat with nothing pending, with no entry
    on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill take-profit,
    added completed-bar stop loss and exit latch.
    """

    def __init__(self, config: LowHighTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            lowest_close_lookback=int(config.lowest_close_lookback),
            highest_close_lookback=int(config.highest_close_lookback),
            use_take_profit=config.use_take_profit,
            take_profit_pct=float(config.take_profit_pct),
            use_ema_filter=config.use_ema_filter,
            ema_length=int(config.ema_length),
        )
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
            self._signals.advance(data.close.as_double(), entry_price=None)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        entry = self._average_entry() if is_long else None
        close = bar.close.as_double()
        signals = self._signals.advance(close, entry_price=entry)
        stop_hit = is_long and (
            entry is None
            or bar.low.as_double() * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        if is_long:
            if signals.exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signals.enter_long:
            quantity = self._qty(close)
            if quantity is not None:
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.BUY,
                        quantity=quantity,
                    ),
                )

    def _average_entry(self) -> float | None:
        """Actual average fill of the strategy position; None without a usable record."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._signals.reset()
        self._exit_pending = False

from __future__ import annotations

from datetime import timedelta
from enum import Enum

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-reversal-moving-average-combination-strategy"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


class SignalDirection(Enum):
    """Represent a new long or short ribbon signal."""

    LONG = "long"
    SHORT = "short"


class ExitReason(Enum):
    """Identify the first enabled source exit condition on a completed bar."""

    TAKE_PROFIT = "take_profit"
    STOP_LOSS = "stop_loss"
    TRAILING_STOP = "trailing_stop"


def advance_ribbon_count(
    spread: float,
    previous_spread: float | None,
    previous_count: int,
    positive: bool,
) -> int:
    """Return the Pine-style consecutive count for an expanding ribbon spread."""
    if previous_spread is None:
        return 0
    expanding = spread > previous_spread if positive else spread < previous_spread
    aligned = spread > 0.0 if positive else spread < 0.0
    return previous_count + 1 if aligned and expanding else 0


def ribbon_entry_direction(
    average_up_count: int,
    average_down_count: int,
    fast_up_count: int,
    fast_down_count: int,
    slow_up_count: int,
    slow_down_count: int,
    previous_long_active: bool,
    previous_short_active: bool,
) -> tuple[SignalDirection | None, bool, bool]:
    """Return a new direction and the current long/short signal activation state."""
    long_active = average_up_count >= 2 and fast_up_count >= 2 and slow_up_count >= 2
    short_active = average_down_count >= 2 and fast_down_count >= 2 and slow_down_count >= 2
    if long_active and not previous_long_active:
        return SignalDirection.LONG, long_active, short_active
    if short_active and not previous_short_active:
        return SignalDirection.SHORT, long_active, short_active
    return None, long_active, short_active


def source_exit_reason(
    direction: SignalDirection,
    entry_price: float,
    high_water: float,
    low_water: float,
    body_high: float,
    body_low: float,
    trailing_stop_enabled: bool,
    trailing_stop_pct: float,
    take_profit_enabled: bool,
    take_profit_pct: float,
    trailing_profit_pct: float,
    stop_loss_enabled: bool,
    stop_loss_pct: float,
) -> ExitReason | None:
    """Return the enabled FMZ exit reached by the completed candle body."""
    trailing_stop = trailing_stop_pct / 100.0
    take_profit = take_profit_pct / 100.0
    trailing_profit = min(trailing_profit_pct, take_profit_pct) / 100.0
    stop_loss = stop_loss_pct / 100.0

    if direction is SignalDirection.LONG:
        if (
            take_profit_enabled
            and high_water >= entry_price * (1.0 + take_profit)
            and body_low <= high_water * (1.0 - trailing_profit)
        ):
            return ExitReason.TAKE_PROFIT
        if stop_loss_enabled and body_low <= entry_price * (1.0 - stop_loss):
            return ExitReason.STOP_LOSS
        if trailing_stop_enabled and body_low <= high_water * (1.0 - trailing_stop):
            return ExitReason.TRAILING_STOP
        return None

    if (
        take_profit_enabled
        and low_water <= entry_price * (1.0 - take_profit)
        and body_high >= low_water * (1.0 + trailing_profit)
    ):
        return ExitReason.TAKE_PROFIT
    if stop_loss_enabled and body_high >= entry_price * (1.0 + stop_loss):
        return ExitReason.STOP_LOSS
    if trailing_stop_enabled and body_high >= low_water * (1.0 + trailing_stop):
        return ExitReason.TRAILING_STOP
    return None


class MomentumReversalMovingAverageCombinationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ four-EMA ribbon strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_lower_period: PositiveInt = 5
    fast_upper_period: PositiveInt = 25
    slow_lower_period: PositiveInt = 28
    slow_upper_period: PositiveInt = 72
    warmup_days: PositiveInt = 1
    use_renko_body: bool = True
    trailing_stop_enabled: bool = True
    trailing_stop_pct: PositiveFloat = 3.0
    take_profit_enabled: bool = True
    take_profit_pct: PositiveFloat = 3.0
    trailing_profit_pct: PositiveFloat = 1.0
    stop_loss_enabled: bool = False
    stop_loss_pct: PositiveFloat = 3.0
    hard_stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00007336


class MomentumReversalMovingAverageCombination(Strategy):
    """Migrate the completed three-minute bar behavior of FMZ strategy 433073.

    Strategy Refactor V3: the legacy fixed ``quantity`` (1 HYPE) is replaced by the
    shared capital-fraction decision with the Runtime exposure snapshot; entries only
    from flat with nothing pending. Source exits are anchored on the actual average
    fill (``avg_px_open``) and the added always-on ``hard_stop_loss_pct`` (the source
    stop is disabled by default) or a position without strategy trade state (for
    example after a restart) cancels open orders and latches reduce-only closes until
    actually flat with nothing pending.
    """

    def __init__(self, config: MomentumReversalMovingAverageCombinationConfig) -> None:
        if config.trailing_profit_pct > config.take_profit_pct:
            raise ValueError("Trailing profit percentage cannot exceed take profit percentage")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        for name in ("hard_stop_loss_pct", "stop_loss_pct", "trailing_stop_pct"):
            if not STOP_LOSS_PCT_MIN <= float(getattr(config, name)) <= STOP_LOSS_PCT_MAX:
                raise ValueError(f"{name} must be within [0.1, 99.99]")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_lower_ema = ExponentialMovingAverage(config.fast_lower_period)
        self.fast_upper_ema = ExponentialMovingAverage(config.fast_upper_period)
        self.slow_lower_ema = ExponentialMovingAverage(config.slow_lower_period)
        self.slow_upper_ema = ExponentialMovingAverage(config.slow_upper_period)
        self._previous_average_spread: float | None = None
        self._previous_fast_spread: float | None = None
        self._previous_slow_spread: float | None = None
        self._average_up_count = 0
        self._average_down_count = 0
        self._fast_up_count = 0
        self._fast_down_count = 0
        self._slow_up_count = 0
        self._slow_down_count = 0
        self._long_signal_active = False
        self._short_signal_active = False
        self._trade_direction: SignalDirection | None = None
        self._high_water: float | None = None
        self._low_water: float | None = None
        self._exit_pending = False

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
            self._update_ribbons(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        direction = self._update_ribbons(bar.close.as_double())
        if not self._indicators_initialized():
            return
        if self._exit_pending and self._latch_exit():
            return

        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        body_high, body_low = self._source_bar_extremes(bar)
        if self._trade_direction is None:
            if in_position:
                # A position without strategy trade state (e.g. after a restart) is closed.
                self._latch_exit()
                return
            if direction is not None:
                self._open_trade(direction, bar.close.as_double(), body_high, body_low)
            return
        if not in_position:
            if not self._has_pending_orders():
                # The entry never filled or the position was closed elsewhere.
                self._clear_trade()
            return

        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0 or self._hard_stop_hit(entry, bar):
            self._close_trade()
            return

        self._high_water = max(self._high_water or body_high, body_high)
        self._low_water = min(self._low_water or body_low, body_low)
        assert self._high_water is not None
        assert self._low_water is not None
        reason = source_exit_reason(
            direction=self._trade_direction,
            entry_price=entry,
            high_water=self._high_water,
            low_water=self._low_water,
            body_high=body_high,
            body_low=body_low,
            trailing_stop_enabled=self.config.trailing_stop_enabled,
            trailing_stop_pct=self.config.trailing_stop_pct,
            take_profit_enabled=self.config.take_profit_enabled,
            take_profit_pct=self.config.take_profit_pct,
            trailing_profit_pct=self.config.trailing_profit_pct,
            stop_loss_enabled=self.config.stop_loss_enabled,
            stop_loss_pct=self.config.stop_loss_pct,
        )
        if reason is not None:
            self._close_trade()

    def _hard_stop_hit(self, entry: float, bar: Bar) -> bool:
        """Always-on percent loss exit from the actual average fill on the bar extremes."""
        pct = float(self.config.hard_stop_loss_pct)
        if self._trade_direction is SignalDirection.LONG:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _update_ribbons(self, close: float) -> SignalDirection | None:
        """Update four EMAs and return only the first bar of a combined signal."""
        self.fast_lower_ema.update_raw(close)
        self.fast_upper_ema.update_raw(close)
        self.slow_lower_ema.update_raw(close)
        self.slow_upper_ema.update_raw(close)

        fast_average = (self.fast_lower_ema.value + self.fast_upper_ema.value) / 2.0
        slow_average = (self.slow_lower_ema.value + self.slow_upper_ema.value) / 2.0
        average_spread = fast_average - slow_average
        fast_spread = self.fast_lower_ema.value - self.fast_upper_ema.value
        slow_spread = self.slow_lower_ema.value - self.slow_upper_ema.value

        self._average_up_count = advance_ribbon_count(
            average_spread, self._previous_average_spread, self._average_up_count, True
        )
        self._average_down_count = advance_ribbon_count(
            average_spread, self._previous_average_spread, self._average_down_count, False
        )
        self._fast_up_count = advance_ribbon_count(
            fast_spread, self._previous_fast_spread, self._fast_up_count, True
        )
        self._fast_down_count = advance_ribbon_count(
            fast_spread, self._previous_fast_spread, self._fast_down_count, False
        )
        self._slow_up_count = advance_ribbon_count(
            slow_spread, self._previous_slow_spread, self._slow_up_count, True
        )
        self._slow_down_count = advance_ribbon_count(
            slow_spread, self._previous_slow_spread, self._slow_down_count, False
        )
        self._previous_average_spread = average_spread
        self._previous_fast_spread = fast_spread
        self._previous_slow_spread = slow_spread

        direction, self._long_signal_active, self._short_signal_active = ribbon_entry_direction(
            self._average_up_count,
            self._average_down_count,
            self._fast_up_count,
            self._fast_down_count,
            self._slow_up_count,
            self._slow_down_count,
            self._long_signal_active,
            self._short_signal_active,
        )
        return direction

    def _indicators_initialized(self) -> bool:
        return (
            self.fast_lower_ema.initialized
            and self.fast_upper_ema.initialized
            and self.slow_lower_ema.initialized
            and self.slow_upper_ema.initialized
        )

    def _source_bar_extremes(self, bar: Bar) -> tuple[float, float]:
        """Return body extremes in the default Renko mode, otherwise full OHLC extremes."""
        if self.config.use_renko_body:
            open_price = bar.open.as_double()
            close_price = bar.close.as_double()
            return max(open_price, close_price), min(open_price, close_price)
        return bar.high.as_double(), bar.low.as_double()

    def _open_trade(
        self,
        direction: SignalDirection,
        entry_price: float,
        body_high: float,
        body_low: float,
    ) -> None:
        """Activate the source trade state and submit its single sized market entry."""
        if self._has_pending_orders():
            return
        quantity = self._qty(entry_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
            quantity=quantity,
        )
        self._trade_direction = direction
        self._high_water = body_high
        self._low_water = body_low
        self.submit_order(order)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_trade(self) -> None:
        self._trade_direction = None
        self._high_water = None
        self._low_water = None

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _close_trade(self) -> None:
        """Close the current source trade without opening the opposite side."""
        self._clear_trade()
        self._latch_exit()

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
        self._clear_trade()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_lower_ema.reset()
        self.fast_upper_ema.reset()
        self.slow_lower_ema.reset()
        self.slow_upper_ema.reset()
        self._previous_average_spread = None
        self._previous_fast_spread = None
        self._previous_slow_spread = None
        self._average_up_count = 0
        self._average_down_count = 0
        self._fast_up_count = 0
        self._fast_down_count = 0
        self._slow_up_count = 0
        self._slow_down_count = 0
        self._long_signal_active = False
        self._short_signal_active = False
        self._clear_trade()
        self._exit_pending = False

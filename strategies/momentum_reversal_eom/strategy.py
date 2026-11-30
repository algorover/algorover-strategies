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


STRATEGY_SLUG = "momentum-reversal-eom"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return the Pine-compatible stochastic value for one completed window."""
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Return the sticky 123 reversal state used by the FMZ source."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def ease_of_movement_value(
    *,
    high: float,
    low: float,
    volume: float,
    prior_half_range: float,
    older_half_range: float,
) -> float:
    """Return the exact second-difference EOM value computed by the Pine code."""
    price_range = high - low
    if price_range == 0.0:
        return 0.0
    box_ratio = volume / price_range
    if box_ratio == 0.0:
        return 0.0
    current_half_range = price_range * 0.5
    midpoint_move = current_half_range - prior_half_range
    prior_midpoint_move = prior_half_range - older_half_range
    return 1_000_000.0 * (midpoint_move - prior_midpoint_move) / box_ratio


def eom_state(value: float, *, buy_zone: float, sell_zone: float, previous: int) -> int:
    """Return the sticky EOM direction after applying the source thresholds."""
    if value > buy_zone:
        return 1
    if value < sell_zone:
        return -1
    return previous


class MomentumReversalEomConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: float = 50.0
    eom_buy_zone: float = 4000.0
    eom_sell_zone: float = -4000.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MomentumReversalEom(Strategy):
    """Combine the sticky 123 reversal and EOM states from FMZ strategy 432209.

    Both legs must agree on a completed one-hour bar. Disagreement closes the
    current position, while a matching opposite signal reverses the position.

    Strategy Refactor V3: openings are sized by the shared capital-fraction decision
    with the Runtime exposure snapshot (legacy notional_fraction 0.3 of balance maps to
    order_fraction 0.3 at leverage 1; no account-balance reads). A reversal closes
    reduce-only first and opens the new side only once ``on_position_closed`` proves
    the account flat with nothing pending (same bar only). Disagreement exits and the
    added ``stop_loss_pct`` loss exit from the actual average fill cancel open orders
    and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MomentumReversalEomConfig) -> None:
        super().__init__(config)
        if not 0.0 < config.stochastic_level < 100.0:
            raise ValueError("stochastic_level must be between 0 and 100")
        if config.eom_sell_zone >= config.eom_buy_zone:
            raise ValueError("eom_sell_zone must be less than eom_buy_zone")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=3)
        self._half_ranges: deque[float] = deque(maxlen=3)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_position = 0
        self._eom_position = 0
        self._desired = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        exiting = self._risk_exit(bar)
        self._advance(bar, trade=not exiting)

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the exit latch and loss exit; True while an exit is in progress."""
        if self._exit_pending and self._latch_exit():
            return True
        if self._has_pending():
            return False
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return True
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._half_ranges.append((high - low) * 0.5)

        period = int(self.config.stochastic_period)
        if len(self._highs) < period or len(self._closes) < 3 or len(self._half_ranges) < 3:
            return None

        raw = stochastic_value(
            close,
            tuple(list(self._highs)[-period:]),
            tuple(list(self._lows)[-period:]),
        )
        if raw is None:
            return None
        self._raw_stoch.append(raw)
        if len(self._raw_stoch) < int(self.config.stochastic_k_smoothing):
            return None

        fast = sum(self._raw_stoch) / len(self._raw_stoch)
        self._fast_stoch.append(fast)
        if len(self._fast_stoch) < int(self.config.stochastic_d_period):
            return None

        slow = sum(self._fast_stoch) / len(self._fast_stoch)
        self._reversal_position = reversal123_state(
            (self._closes[0], self._closes[1], self._closes[2]),
            fast=fast,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_position,
        )
        eom_value = ease_of_movement_value(
            high=high,
            low=low,
            volume=volume,
            prior_half_range=self._half_ranges[1],
            older_half_range=self._half_ranges[0],
        )
        self._eom_position = eom_state(
            eom_value,
            buy_zone=float(self.config.eom_buy_zone),
            sell_zone=float(self.config.eom_sell_zone),
            previous=self._eom_position,
        )

        combined = 0
        if self._reversal_position == 1 and self._eom_position == 1:
            combined = 1
        elif self._reversal_position == -1 and self._eom_position == -1:
            combined = -1
        if self.config.trade_reverse and combined != 0:
            combined = -combined

        if combined == self._desired:
            return combined
        self._desired = combined
        if trade and not self._has_pending():
            self._rebalance(combined, close)
        return combined

    def _rebalance(self, desired: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self._latch_exit()
            return
        if desired == 1:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._half_ranges.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._reversal_position = 0
        self._eom_position = 0
        self._desired = 0
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "dual-indicator-quantitative-strategy"


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return the Pine stochastic value for one complete lookback window."""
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
    """Apply the source reversal conditions and retain its sticky state."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def ravi_state(
    fast_ma: float,
    slow_ma: float,
    *,
    trade_line: float,
    previous: int,
) -> int:
    """Apply the source RAVI threshold, including its asymmetric comparison."""
    if slow_ma == 0.0:
        return previous
    ravi = 100.0 * (fast_ma - slow_ma) / slow_ma
    if ravi > trade_line:
        return 1
    if ravi < trade_line:
        return -1
    return previous


class DualIndicatorQuantitativeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    ravi_fast_period: PositiveInt = 7
    ravi_slow_period: PositiveInt = 65
    ravi_trade_line: float = 0.14
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DualIndicatorQuantitativeStrategy(Strategy):
    """Combine the source 123 Reversal and RAVI signals on hourly bars.

    FMZ 436094 enters only when both sticky indicator states agree and closes
    all positions whenever they disagree. The source defines no stop loss or
    take profit; this migration adds ``stop_loss_pct`` measured from the actual
    average fill and checked on completed bars, with a persistent reduce-only
    exit latch. Openings use managed capital-fraction sizing with the Runtime
    exposure snapshot; an opposite signal closes reduce-only first and opens
    only once ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: DualIndicatorQuantitativeStrategyConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.stochastic_period))
        self._lows: deque[float] = deque(maxlen=int(config.stochastic_period))
        self._closes: deque[float] = deque(maxlen=max(int(config.ravi_slow_period), 3))
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_position = 0
        self._ravi_position = 0
        self._desired = 0
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
        self._last_close: float | None = None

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
        self._last_close = bar.close.as_double()
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_breached(bar, side):
            if self._latch_exit(side != 0):
                self._advance(bar, trade=False)
                return
        self._advance(bar, trade=True)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_breached(self, bar: Bar, side: int) -> bool:
        """Return whether the completed bar breached the percent stop from the average fill."""
        if side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        average = float(positions[0].avg_px_open)
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and reduce-only close; return True while the exit is in progress."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only when flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_entry = None
        self._enter(side, self._last_close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(close)

        if len(self._highs) < self.config.stochastic_period:
            return None

        raw_stoch = stochastic_value(close, tuple(self._highs), tuple(self._lows))
        if raw_stoch is not None:
            self._raw_stoch.append(raw_stoch)
        if len(self._raw_stoch) < self.config.stochastic_k_smoothing:
            return None

        fast_stoch = sum(self._raw_stoch) / len(self._raw_stoch)
        self._fast_stoch.append(fast_stoch)
        if (
            len(self._fast_stoch) < self.config.stochastic_d_period
            or len(self._closes) < self.config.ravi_slow_period
        ):
            return None

        slow_stoch = sum(self._fast_stoch) / len(self._fast_stoch)
        closes3 = (self._closes[-3], self._closes[-2], self._closes[-1])
        self._reversal_position = reversal123_state(
            closes3,
            fast=fast_stoch,
            slow=slow_stoch,
            level=float(self.config.stochastic_level),
            previous=self._reversal_position,
        )

        closes = tuple(self._closes)
        fast_period = int(self.config.ravi_fast_period)
        slow_period = int(self.config.ravi_slow_period)
        fast_ma = sum(closes[-fast_period:]) / fast_period
        slow_ma = sum(closes[-slow_period:]) / slow_period
        self._ravi_position = ravi_state(
            fast_ma,
            slow_ma,
            trade_line=float(self.config.ravi_trade_line),
            previous=self._ravi_position,
        )

        combined = 0
        if self._reversal_position == 1 and self._ravi_position == 1:
            combined = 1
        elif self._reversal_position == -1 and self._ravi_position == -1:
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
        self._pending_entry = None

        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        if is_long or is_short:
            # Close-then-open reversal: never open while the opposite side is live.
            self._pending_entry = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                    reduce_only=False,
                ),
            )

    def _quantity(self, price: float):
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._reversal_position = 0
        self._ravi_position = 0
        self._desired = 0
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None

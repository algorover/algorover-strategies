from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-reversal-breakout"


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period

    def reset(self) -> None:
        self._values.clear()


def _reversal_state(
    close_two_back: float,
    close_previous: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
    previous_state: int,
) -> int:
    """Return the persistent FMZ 123-reversal state for one completed bar."""
    if close_two_back < close_previous and close > close_previous and fast < slow and fast > level:
        return 1
    if close_two_back > close_previous and close < close_previous and fast > slow and fast < level:
        return -1
    return previous_state


def _divergence_state(
    close: float,
    moving_average: float,
    sell_zone: float,
    buy_zone: float,
    previous_state: int,
) -> int:
    """Return the persistent price-to-MA divergence state used by the source."""
    divergence = abs(close - moving_average) * 100.0 / close
    if divergence < buy_zone:
        return 1
    if divergence > sell_zone:
        return -1
    return previous_state


class DualMovingAverageReversalBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    divergence_length: PositiveInt = 14
    sell_zone: PositiveFloat = 0.54
    buy_zone: PositiveFloat = 0.03
    trade_reverse: bool = False
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMovingAverageReversalBreakout(Strategy):
    """Combine persistent 123-reversal and price-to-MA divergence signals.

    The implementation follows FMZ strategy 435701. A position exists only while
    both component states agree. A neutral combined signal closes any open
    position, and the optional source reversal switch inverts entry direction.

    Strategy Refactor V3 (2026-09-25): openings use the shared managed capital
    fraction with the Runtime exposure snapshot; a reversal closes reduce-only
    first and opens only in ``on_position_closed`` once flat with no pending
    orders. An added ``stop_loss_pct`` stop from the actual average fill is
    checked on completed bars and latches a reduce-only close until flat.
    """

    def __init__(self, config: DualMovingAverageReversalBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.reversal_length), int(config.divergence_length)) + 2
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.k_smoothing))
        self._fast_sma = _RollingSma(int(config.k_smoothing))
        self._slow_sma = _RollingSma(int(config.d_length))
        self._close_sma = _RollingSma(int(config.divergence_length))
        self._reversal_position = 0
        self._divergence_position = 0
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
        signal = self._advance(bar, trade=True)
        close = bar.close.as_double()
        self._last_close = close
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry = None
        if self._risk_exit_or_latch(bar):
            return
        if signal is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signal == 1 and not is_long:
            self._target(OrderSide.BUY, close, in_position=is_short)
        elif signal == -1 and not is_short:
            self._target(OrderSide.SELL, close, in_position=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        raw_stoch = self._stochastic()
        fast = None if raw_stoch is None else self._fast_sma.update(raw_stoch)
        slow = None if fast is None else self._slow_sma.update(fast)
        moving_average = self._close_sma.update(close)
        if fast is None or slow is None or moving_average is None or len(self._closes) < 3:
            return None

        closes = list(self._closes)
        self._reversal_position = _reversal_state(
            closes[-3],
            closes[-2],
            closes[-1],
            fast,
            slow,
            float(self.config.level),
            self._reversal_position,
        )
        self._divergence_position = _divergence_state(
            close,
            moving_average,
            float(self.config.sell_zone),
            float(self.config.buy_zone),
            self._divergence_position,
        )
        if not trade:
            return None
        signal = self._reversal_position if self._reversal_position == self._divergence_position else 0
        return -signal if self.config.trade_reverse else signal

    def _stochastic(self) -> float | None:
        length = int(self.config.reversal_length)
        if len(self._highs) < length:
            return None
        highest = max(list(self._highs)[-length:])
        lowest = min(list(self._lows)[-length:])
        if highest == lowest:
            return 0.0
        return 100.0 * (self._closes[-1] - lowest) / (highest - lowest)

    def _risk_exit_or_latch(self, bar: Bar) -> bool:
        """Run the percent stop and the persistent exit latch; return True when handled."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar, is_long=is_long, is_short=is_short):
            self._latch_risk_exit(is_long or is_short)
            return True
        return False

    def _stop_breached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        """Return whether a completed bar traded through the percent stop of the actual fill."""
        if not is_long and not is_short:
            return False
        average = self._average_entry()
        if average is None:
            # Position without a known fill (restart/external): exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _latch_risk_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _target(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        """Close-then-open: an opposite position is closed reduce-only before any opening."""
        if in_position:
            self._pending_entry = side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._pending_entry = None
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the account is flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._pending_entry = None
        self._enter(side, self._last_close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._exit_pending = False
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_sma.reset()
        self._slow_sma.reset()
        self._close_sma.reset()
        self._reversal_position = 0
        self._divergence_position = 0
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None

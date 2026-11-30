from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "dual-moving-average-price-reversal-breakout"


class DualMovingAveragePriceReversalBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    envelope_period: PositiveInt = 9
    percent_above: PositiveFloat = 0.5
    percent_below: PositiveFloat = 0.5
    displacement: PositiveInt = 13
    reverse: bool = False
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class _Signal:
    """Combined position target generated from one completed bar."""

    target: int


class _SignalEngine:
    """Maintain Pine-compatible indicator and persistent sub-signal state."""

    def __init__(
        self,
        reversal_length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        envelope_period: int,
        percent_above: float,
        percent_below: float,
        displacement: int,
        reverse: bool,
    ) -> None:
        self.reversal_length = reversal_length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.envelope_period = envelope_period
        self.percent_above = percent_above
        self.percent_below = percent_below
        self.displacement = displacement
        self.reverse = reverse
        self._highs: deque[float] = deque(maxlen=reversal_length)
        self._lows: deque[float] = deque(maxlen=reversal_length)
        self._closes: deque[float] = deque(maxlen=3)
        self._stoch_k: deque[float] = deque(maxlen=k_smoothing)
        self._fast_values: deque[float] = deque(maxlen=d_length)
        self._ema_seed: deque[float] = deque(maxlen=envelope_period)
        self._ema_values: deque[float] = deque(maxlen=displacement + 1)
        self._ema: float | None = None
        self._reversal_position = 0
        self._envelope_position = 0

    def update(self, high: float, low: float, close: float) -> _Signal:
        """Consume a completed bar and return the combined target position."""

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        fast = self._update_stochastic(close)
        slow = self._update_slow(fast)
        displaced_ema = self._update_ema(close)

        if fast is not None and slow is not None and len(self._closes) == 3:
            self._reversal_position = self.reversal_position(
                tuple(self._closes),
                fast,
                slow,
                self.level,
                self._reversal_position,
            )
        if displaced_ema is not None:
            self._envelope_position = self.envelope_position(
                close,
                displaced_ema,
                self.percent_above,
                self.percent_below,
                self._envelope_position,
            )

        target = self.combine_positions(self._reversal_position, self._envelope_position)
        if self.reverse:
            target = -target
        return _Signal(target=target)

    def _update_stochastic(self, close: float) -> float | None:
        if len(self._highs) < self.reversal_length:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._stoch_k.append(raw)
        if len(self._stoch_k) < self.k_smoothing:
            return None
        return sum(self._stoch_k) / len(self._stoch_k)

    def _update_slow(self, fast: float | None) -> float | None:
        if fast is None:
            return None
        self._fast_values.append(fast)
        if len(self._fast_values) < self.d_length:
            return None
        return sum(self._fast_values) / len(self._fast_values)

    def _update_ema(self, close: float) -> float | None:
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) < self.envelope_period:
                return None
            self._ema = sum(self._ema_seed) / self.envelope_period
        else:
            alpha = 2.0 / (self.envelope_period + 1.0)
            self._ema = alpha * close + (1.0 - alpha) * self._ema
        self._ema_values.append(self._ema)
        if len(self._ema_values) < self.displacement + 1:
            return None
        return self._ema_values[0]

    @staticmethod
    def reversal_position(
        closes: tuple[float, float, float],
        fast: float,
        slow: float,
        level: float,
        previous: int,
    ) -> int:
        """Apply the source 123 reversal conditions without changing their direction."""

        two_bars_ago, previous_close, close = closes
        if (
            two_bars_ago < previous_close
            and close > previous_close
            and fast < slow
            and fast > level
        ):
            return 1
        if (
            two_bars_ago > previous_close
            and close < previous_close
            and fast > slow
            and fast < level
        ):
            return -1
        return previous

    @staticmethod
    def envelope_position(
        close: float,
        displaced_ema: float,
        percent_above: float,
        percent_below: float,
        previous: int,
    ) -> int:
        """Apply the displaced EMA envelope conditions and persistent state."""

        top = displaced_ema * (100.0 + percent_above) / 100.0
        bottom = displaced_ema * (100.0 - percent_below) / 100.0
        if close < bottom:
            return 1
        if close > top:
            return -1
        return previous

    @staticmethod
    def combine_positions(reversal: int, envelope: int) -> int:
        """Return a target only while both persistent sub-signals agree."""

        if reversal == envelope == 1:
            return 1
        if reversal == envelope == -1:
            return -1
        return 0


class DualMovingAveragePriceReversalBreakout(Strategy):
    """Port of FMZ 434611 using completed two-hour bars.

    A persistent 123 stochastic reversal signal is combined with a persistent
    displaced EMA envelope signal. Agreement enters or maintains the matching
    side, disagreement closes the current position, and the optional source
    reverse flag swaps long and short targets.

    Strategy Refactor V3 (2026-09-25): openings use the shared managed capital
    fraction with the Runtime exposure snapshot; a reversal closes reduce-only
    first and opens only in ``on_position_closed`` once flat with no pending
    orders. An added ``stop_loss_pct`` stop from the actual average fill is
    checked on completed bars and latches a reduce-only close until flat.
    """

    def __init__(self, config: DualMovingAveragePriceReversalBreakoutConfig) -> None:
        super().__init__(config)
        if config.level > 100.0:
            raise ValueError("level must be <= 100")
        if config.percent_above > 100.0 or config.percent_below > 100.0:
            raise ValueError("envelope percentages must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            reversal_length=int(config.reversal_length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            envelope_period=int(config.envelope_period),
            percent_above=float(config.percent_above),
            percent_below=float(config.percent_below),
            displacement=int(config.displacement),
            reverse=bool(config.reverse),
        )
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        warmup_start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=warmup_start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._feed_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._feed_bar(bar)
        close = bar.close.as_double()
        self._last_close = close
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry = None
        if self._risk_exit_or_latch(bar):
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal.target == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal.target == 1 and not is_long:
            self._target(OrderSide.BUY, close, in_position=is_short)
        elif signal.target == -1 and not is_short:
            self._target(OrderSide.SELL, close, in_position=is_long)

    def _feed_bar(self, bar: Bar) -> _Signal:
        """Update source-bar state and return the new position target."""

        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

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

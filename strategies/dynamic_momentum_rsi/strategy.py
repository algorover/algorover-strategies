from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor, isfinite, sqrt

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


STRATEGY_SLUG = "dynamic-momentum-rsi"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


def _map_correlation_to_length(correlation: float | None, minimum: int, maximum: int) -> int:
    """Map a valid correlation to the FMZ dynamic RSI range."""
    if correlation is None or not isfinite(correlation) or correlation < -1.0 or correlation > 1.0:
        return minimum
    mapped = (1.0 - correlation) * (maximum - minimum) / 2.0
    return minimum + floor(mapped + 0.5)


def _crossed_over_level(previous: float | None, current: float, level: float) -> bool:
    return previous is not None and previous <= level and current > level


def _crossed_under_level(previous: float | None, current: float, level: float) -> bool:
    return previous is not None and previous >= level and current < level


class _DynamicRma:
    """Wilder moving average whose alpha follows the current dynamic length."""

    def __init__(self, maximum_length: int) -> None:
        self._samples: deque[float] = deque(maxlen=maximum_length)
        self.value: float | None = None

    def update(self, sample: float, length: int) -> float | None:
        self._samples.append(sample)
        if self.value is None:
            if len(self._samples) < length:
                return None
            recent = list(self._samples)[-length:]
            self.value = sum(recent) / length
        else:
            alpha = 1.0 / length
            self.value = alpha * sample + (1.0 - alpha) * self.value
        return self.value


class _DynamicMomentumRsiSignal:
    """Pure close-price signal engine matching the Pine calculations."""

    def __init__(
        self,
        momentum_length: int,
        min_rsi_length: int,
        max_rsi_length: int,
        overbought: float,
        oversold: float,
    ) -> None:
        self.momentum_length = momentum_length
        self.min_rsi_length = min_rsi_length
        self.max_rsi_length = max_rsi_length
        self.overbought = overbought
        self.oversold = oversold
        self._closes: deque[float] = deque(maxlen=momentum_length)
        self._pairs: deque[tuple[float, float]] = deque(maxlen=momentum_length)
        self._gain_rma = _DynamicRma(max_rsi_length)
        self._loss_rma = _DynamicRma(max_rsi_length)
        self._previous_close: float | None = None
        self._previous_rsi: float | None = None
        self.rsi_length = min_rsi_length
        self.rsi: float | None = None

    def update(self, close: float) -> tuple[bool, bool] | None:
        correlation = self._update_correlation(close)
        self.rsi_length = _map_correlation_to_length(
            correlation,
            self.min_rsi_length,
            self.max_rsi_length,
        )
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        average_gain = self._gain_rma.update(max(change, 0.0), self.rsi_length)
        average_loss = self._loss_rma.update(max(-change, 0.0), self.rsi_length)
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            current_rsi = 100.0 if average_gain > 0.0 else float("nan")
        else:
            current_rsi = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
        if not isfinite(current_rsi):
            self._previous_rsi = None
            self.rsi = None
            return None

        signals = (
            _crossed_over_level(self._previous_rsi, current_rsi, self.oversold),
            _crossed_under_level(self._previous_rsi, current_rsi, self.overbought),
        )
        self._previous_rsi = current_rsi
        self.rsi = current_rsi
        return signals

    def _update_correlation(self, close: float) -> float | None:
        momentum = None
        if len(self._closes) == self.momentum_length:
            momentum = close - self._closes[0]
        self._closes.append(close)
        if momentum is None:
            return None
        self._pairs.append((close, momentum))
        if len(self._pairs) < self.momentum_length:
            return None
        prices = [pair[0] for pair in self._pairs]
        momentums = [pair[1] for pair in self._pairs]
        price_mean = sum(prices) / self.momentum_length
        momentum_mean = sum(momentums) / self.momentum_length
        covariance = sum(
            (price - price_mean) * (value - momentum_mean)
            for price, value in self._pairs
        )
        price_variance = sum((price - price_mean) ** 2 for price in prices)
        momentum_variance = sum((value - momentum_mean) ** 2 for value in momentums)
        denominator = sqrt(price_variance * momentum_variance)
        if denominator == 0.0:
            return None
        return covariance / denominator


class DynamicMomentumRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 10
    min_rsi_length: PositiveInt = 20
    max_rsi_length: PositiveInt = 50
    overbought: float = 70.0
    oversold: float = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class DynamicMomentumRsi(Strategy):
    """Dynamic RSI reversal strategy migrated from FMZ strategy 428620.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. A reversal closes the open side reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) is checked on
    completed bars from the actual average fill and latches a reduce-only exit until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces balance-based
    ``notional_fraction``; close-then-open reversal; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMomentumRsiConfig) -> None:
        super().__init__(config)
        if config.min_rsi_length > config.max_rsi_length:
            raise ValueError("min_rsi_length must be <= max_rsi_length")
        if not 0.0 <= config.oversold <= 100.0:
            raise ValueError("oversold must be between 0 and 100")
        if not 0.0 <= config.overbought <= 100.0:
            raise ValueError("overbought must be between 0 and 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = self._new_signal()

    def _new_signal(self) -> _DynamicMomentumRsiSignal:
        return _DynamicMomentumRsiSignal(
            momentum_length=int(self.config.momentum_length),
            min_rsi_length=int(self.config.min_rsi_length),
            max_rsi_length=int(self.config.max_rsi_length),
            overbought=float(self.config.overbought),
            oversold=float(self.config.oversold),
        )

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
            self._signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signal.update(bar.close.as_double())
        blocked, is_long, is_short = self._guard(bar)
        if blocked or signals is None:
            return
        long_signal, short_signal = signals
        side = OrderSide.BUY if long_signal else OrderSide.SELL if short_signal else None
        self._route(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _route(self, side: OrderSide | None, close: float, *, is_long: bool, is_short: bool) -> None:
        """Enter when flat; for an opposite side close reduce-only first and defer the entry."""
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _guard(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long, is_short)."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return True, is_long, is_short
            return False, False, False
        return False, is_long, is_short

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signal = self._new_signal()

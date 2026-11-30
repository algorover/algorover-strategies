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


STRATEGY_SLUG = "trend-surfing-double-moving-average-crossover"


def evaluate_signal(
    *,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    roc: float,
    close: float,
    ema_200: float,
    rsi: float,
) -> tuple[bool, bool]:
    """Return the source long and short conditions as ``(long, short)``."""
    long_signal = (
        previous_fast <= previous_slow
        and fast > slow
        and roc > 0.0
        and close > ema_200
        and rsi > 55.0
    )
    short_signal = (
        previous_fast >= previous_slow
        and fast < slow
        and roc < 0.0
        and close < ema_200
        and rsi < 45.0
    )
    return long_signal, short_signal


class _Sma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    @property
    def value(self) -> float | None:
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)

    def update(self, value: float) -> None:
        self._values.append(value)

    def reset(self) -> None:
        self._values.clear()


class _Ema:
    """Pine-compatible EMA seeded by an SMA of the first complete window."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return
        alpha = 2.0 / (self._period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rma:
    """Pine-compatible Wilder moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return
        self.value = (self.value * (self._period - 1) + value) / self._period

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class TrendSurfingDoubleMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    roc_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    risk_percentage: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class TrendSurfingDoubleMovingAverageCrossover(Strategy):
    """Bidirectional TrendSurfing crossover strategy migrated from FMZ 437677.

    The source uses one-minute bars, fixed one-unit entries, SMA crossovers,
    ROC/EMA/RSI filters, and Pine ``loss``/``profit`` tick-distance exits.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed one
    SOL maps to ``order_fraction`` 0.00075065 (1 x median daily close 75.065 USDT over
    2026-05-22..2026-08-20 / 100000 at leverage 1). The tick-distance bracket is kept as
    the source exit but lives only in memory; the added ``stop_loss_pct`` (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry (``avg_px_open``), then latches (cancel orders, keep closing)
    until flat with nothing pending; a position without a strategy record is closed the
    same way. A reversal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: TrendSurfingDoubleMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.risk_percentage < 0.1 or config.risk_percentage > 5.0:
            raise ValueError("risk_percentage must be between 0.1 and 5.0")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = _Sma(int(config.fast_length))
        self._slow = _Sma(int(config.slow_length))
        self._ema_200 = _Ema(200)
        self._roc_closes: deque[float] = deque(maxlen=int(config.roc_length) + 1)
        self._avg_gain = _Rma(int(config.rsi_length))
        self._avg_loss = _Rma(int(config.rsi_length))
        self._atr = _Rma(14)
        self._previous_close: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_reference = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data, produce_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        if in_position and not risk_exit and not self._exit_pending:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
                # Re-read: a synchronous fill leaves the account flat; otherwise the close is pending.
                is_long = self.portfolio.is_net_long(trade_id)
                is_short = self.portfolio.is_net_short(trade_id)

        long_signal, short_signal = self._advance(bar, produce_signal=True)
        if self._exit_pending or risk_exit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_signal and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_signal and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
        elif is_long or is_short:
            self._refresh_bracket(close=close, long=is_long)

    def _advance(self, bar: Bar, *, produce_signal: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        self._fast.update(close)
        self._slow.update(close)
        self._ema_200.update(close)
        self._roc_closes.append(close)
        self._atr.update(true_range)
        if previous_close is not None:
            change = close - previous_close
            self._avg_gain.update(max(change, 0.0))
            self._avg_loss.update(max(-change, 0.0))
        self._previous_close = close

        fast = self._fast.value
        slow = self._slow.value
        roc = self._roc()
        rsi = self._rsi()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        if fast is not None and slow is not None:
            self._previous_fast = fast
            self._previous_slow = slow
        if (
            not produce_signal
            or fast is None
            or slow is None
            or self._ema_200.value is None
            or roc is None
            or rsi is None
            or previous_fast is None
            or previous_slow is None
        ):
            return False, False
        return evaluate_signal(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            fast=fast,
            slow=slow,
            roc=roc,
            close=close,
            ema_200=self._ema_200.value,
            rsi=rsi,
        )

    def _roc(self) -> float | None:
        if len(self._roc_closes) < self._roc_closes.maxlen:
            return None
        base = self._roc_closes[0]
        return 100.0 * (self._roc_closes[-1] - base) / base if base != 0.0 else None

    def _rsi(self) -> float | None:
        gain = self._avg_gain.value
        loss = self._avg_loss.value
        if gain is None or loss is None:
            return None
        if loss == 0.0:
            return 100.0 if gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    def _refresh_bracket(self, *, close: float, long: bool) -> None:
        if self.instrument is None or self._atr.value is None or self._entry_reference <= 0.0:
            return
        risk_fraction = float(self.config.risk_percentage) / 100.0
        loss_ticks = close - self._atr.value * risk_fraction
        profit_ticks = close + self._atr.value * risk_fraction
        if loss_ticks <= 0.0 or profit_ticks <= 0.0:
            self._clear_bracket()
            return
        tick_size = self.instrument.price_increment.as_double()
        if long:
            self._stop_price = self._entry_reference - loss_ticks * tick_size
            self._take_profit_price = self._entry_reference + profit_ticks * tick_size
        else:
            self._stop_price = self._entry_reference + loss_ticks * tick_size
            self._take_profit_price = self._entry_reference - profit_ticks * tick_size

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._entry_reference = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._entry_reference = price
        self._refresh_bracket(close=price, long=side == OrderSide.BUY)
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._fast.reset()
        self._slow.reset()
        self._ema_200.reset()
        self._roc_closes.clear()
        self._avg_gain.reset()
        self._avg_loss.reset()
        self._atr.reset()
        self._previous_close = None
        self._previous_fast = None
        self._previous_slow = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None

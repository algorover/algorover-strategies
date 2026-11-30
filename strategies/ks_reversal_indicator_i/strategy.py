from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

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


PositionSide = Literal[-1, 0, 1]
STRATEGY_SLUG = "ks-reversal-indicator-i"


class SourceEma:
    """Calculate the source EMA with the first value as its seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class SourceBollingerBands:
    """Calculate Pine SMA bands with population standard deviation."""

    def __init__(self, length: int, multiplier: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.length = length
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=length)
        self.previous_lower: float | None = None
        self.previous_upper: float | None = None
        self.basis: float | None = None
        self.lower: float | None = None
        self.upper: float | None = None

    @property
    def initialized(self) -> bool:
        return self.basis is not None

    def update(self, value: float) -> None:
        self.previous_lower = self.lower
        self.previous_upper = self.upper
        self._values.append(value)
        if len(self._values) < self.length:
            return
        basis = sum(self._values) / self.length
        deviation = sqrt(sum((item - basis) ** 2 for item in self._values) / self.length)
        offset = self.multiplier * deviation
        self.basis = basis
        self.lower = basis - offset
        self.upper = basis + offset

    def reset(self) -> None:
        self._values.clear()
        self.previous_lower = None
        self.previous_upper = None
        self.basis = None
        self.lower = None
        self.upper = None


def source_signals(
    *,
    previous_open: float,
    previous_close: float,
    previous_lower: float,
    previous_upper: float,
    current_basis: float,
    macd_previous: float,
    signal_previous: float,
    macd_two_bars_ago: float,
    signal_two_bars_ago: float,
) -> tuple[bool, bool]:
    """Return source flags as ``(buy_signal, sell_signal)``."""
    body_low = min(previous_open, previous_close)
    body_high = max(previous_open, previous_close)
    buy_signal = (
        body_low <= previous_lower
        and body_high <= current_basis
        and macd_previous > signal_previous
        and macd_two_bars_ago < signal_two_bars_ago
    )
    sell_signal = (
        body_high >= previous_upper
        and body_low >= current_basis
        and macd_previous < signal_previous
        and macd_two_bars_ago > signal_two_bars_ago
    )
    return buy_signal, sell_signal


class KsReversalIndicatorIConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 361785."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast: PositiveInt = 12
    slow: PositiveInt = 26
    signal: PositiveInt = 9
    bollinger_lookback: PositiveInt = 100
    multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class KsReversalIndicatorIStrategy(Strategy):
    """Trade FMZ 361785 reversal signals on completed 30-minute bars.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1.0 contract at the
    benchmark-window median BTCUSDT close 63924.6 = ``initial_capital x leverage x
    order_fraction``). An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with
    no pending orders (the source reversed in one netting order). The added
    ``stop_loss_pct`` loss exit (not in the source) closes when a completed bar
    breaches the percentage from the actual average entry price. Exits latch (cancel
    open orders, keep closing reduce-only) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KsReversalIndicatorIConfig) -> None:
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
        self.fast_ema = SourceEma(config.fast)
        self.slow_ema = SourceEma(config.slow)
        self.signal_ema = SourceEma(config.signal)
        self.bollinger = SourceBollingerBands(config.bollinger_lookback, config.multiplier)
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._macd_history: deque[float] = deque(maxlen=3)
        self._signal_history: deque[float] = deque(maxlen=3)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        buy_signal, sell_signal = self._advance(
            bar, allow_orders=bar.ts_event >= self.config.trade_start_ns,
        )
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        # Open or reverse one source position without same-side pyramiding.
        if buy_signal and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif sell_signal and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, allow_orders: bool) -> tuple[bool, bool]:
        """Update source indicators and return ``(buy_signal, sell_signal)``."""
        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        previous_open = self._previous_open
        previous_close = self._previous_close

        fast_value = self.fast_ema.update(current_close)
        slow_value = self.slow_ema.update(current_close)
        macd_value = fast_value - slow_value
        signal_value = self.signal_ema.update(macd_value)
        self._macd_history.append(macd_value)
        self._signal_history.append(signal_value)
        self.bollinger.update(current_close)
        self._previous_open = current_open
        self._previous_close = current_close

        if (
            not allow_orders
            or previous_open is None
            or previous_close is None
            or self.bollinger.previous_lower is None
            or self.bollinger.previous_upper is None
            or self.bollinger.basis is None
            or len(self._macd_history) < 3
        ):
            return False, False
        return source_signals(
            previous_open=previous_open,
            previous_close=previous_close,
            previous_lower=self.bollinger.previous_lower,
            previous_upper=self.bollinger.previous_upper,
            current_basis=self.bollinger.basis,
            macd_previous=self._macd_history[-2],
            signal_previous=self._signal_history[-2],
            macd_two_bars_ago=self._macd_history[-3],
            signal_two_bars_ago=self._signal_history[-3],
        )

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.bollinger.reset()
        self._previous_open = None
        self._previous_close = None
        self._macd_history.clear()
        self._signal_history.clear()
        self._exit_pending = False
        self._deferred_entry = None

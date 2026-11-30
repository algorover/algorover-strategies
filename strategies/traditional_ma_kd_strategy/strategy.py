from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "traditional-ma-kd-strategy"


def update_smoothed_value(previous: float | None, value: float, period: int) -> float:
    """Apply the FMZ SMA(X, N, 1) recurrence and return the next value."""
    if previous is None:
        return value
    return (value + (period - 1) * previous) / period


def evaluate_signal(*, close: float, ema: float, k: float, d: float) -> int:
    """Return 1 for a long entry, -1 for a short entry, or 0 for no entry."""
    if close > ema and k < d:
        return 1
    if close < ema and k > d:
        return -1
    return 0


def should_exit_position(
    *,
    side: int,
    close: float,
    entry_price: float,
    ema: float,
    stop_loss_pct: float,
) -> bool:
    """Return whether the FMZ close-price stop or conditional profit rule fires."""
    offset = stop_loss_pct * 0.01
    if side > 0:
        stop_hit = close <= entry_price * (1.0 - offset)
        profit_hit = close >= entry_price * (1.0 + offset) and close < ema
        return stop_hit or profit_hit
    if side < 0:
        stop_hit = close >= entry_price * (1.0 + offset)
        profit_hit = close <= entry_price * (1.0 - offset) and close > ema
        return stop_hit or profit_hit
    return False


class TraditionalMaKdStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 120
    kd_period: PositiveInt = 9
    k_smoothing: PositiveInt = 3
    d_smoothing: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class TraditionalMaKdStrategy(Strategy):
    """Port FMZ 128249 EMA and KD entries with close-price exits.

    The source uses 30-minute bars, EMA(120), and KD(9, 3, 3). It enters only
    while flat, keeps the position through opposing entry signals, and exits on
    the source stop or its conditional profit rule.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.1 maps to ``leverage x order_fraction``).
    The source close-price stop and profit exits are measured from the actual average
    fill (``avg_px_open``); either exit cancels open orders and closes reduce-only through
    a persistent latch until flat with nothing pending, and a net position without a
    strategy position record (e.g. after a restart) is closed the same way.
    """

    def __init__(self, config: TraditionalMaKdStrategyConfig) -> None:
        super().__init__(config)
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
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._highs: deque[float] = deque(maxlen=int(config.kd_period))
        self._lows: deque[float] = deque(maxlen=int(config.kd_period))
        self._k: float | None = None
        self._d: float | None = None
        self._bar_count = 0
        self._submitted_side = 0
        self._submitted_entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance(bar, emit_signal=True)
        close = bar.close.as_double()
        ema = float(self._ema.value)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if in_position:
            side = 1 if is_long else -1
            entry_price = self._fill_price()
            if entry_price is None or should_exit_position(
                side=side,
                close=close,
                entry_price=entry_price,
                ema=ema,
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                # Source stop/profit exit from the actual average fill; a net position
                # without a strategy position record is closed rather than held unprotected.
                self._submitted_side = 0
                self._submitted_entry_price = 0.0
                self._latch_exit(True)
            return

        self._submitted_side = 0
        self._submitted_entry_price = 0.0
        if signal > 0:
            self._enter(OrderSide.BUY, close)
        elif signal < 0:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, emit_signal: bool) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._bar_count += 1
        self._ema.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)

        if len(self._highs) < int(self.config.kd_period):
            return 0

        lowest = min(self._lows)
        highest = max(self._highs)
        price_range = highest - lowest
        rsv = 0.0 if price_range == 0.0 else (close - lowest) / price_range * 100.0
        self._k = update_smoothed_value(self._k, rsv, int(self.config.k_smoothing))
        self._d = update_smoothed_value(self._d, self._k, int(self.config.d_smoothing))

        if (
            not emit_signal
            or self._bar_count <= int(self.config.ema_period)
            or not self._ema.initialized
        ):
            return 0
        return evaluate_signal(close=close, ema=float(self._ema.value), k=self._k, d=self._d)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self._submitted_side = 1 if side == OrderSide.BUY else -1
        self._submitted_entry_price = price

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._k = None
        self._d = None
        self._bar_count = 0
        self._submitted_side = 0
        self._submitted_entry_price = 0.0
        self._exit_pending = False

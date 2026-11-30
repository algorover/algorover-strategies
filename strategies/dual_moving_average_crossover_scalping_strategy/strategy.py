from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-scalping-strategy"


def _stop_breached(
    entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Return True when a completed bar breaches the percent stop from the actual entry.

    Compared scaled by 100 so an exact touch is not missed through float rounding; an
    unknown entry fails closed (exit rather than hold unprotected).
    """
    if entry is None:
        return True
    if is_long:
        return low * 100.0 <= entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= entry * (100.0 + stop_loss_pct)


def simple_moving_average(values: list[float], period: int) -> float:
    """Return the arithmetic mean of the latest complete window."""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(values) < period:
        raise ValueError("values must contain a complete window")
    return sum(values[-period:]) / period


def source_entry_side(
    *,
    current_open: float,
    current_close: float,
    previous_open: float,
    previous_close: float,
    moving_average: float,
    above_count: int,
    below_count: int,
    confirm_bars: int,
) -> str | None:
    """Return the FMZ entry side for one completed source bar, if any."""
    bullish_filter = (
        current_close > previous_close
        and current_close > current_open
        and previous_close > previous_open
    )
    if current_close > moving_average and above_count == confirm_bars and bullish_filter:
        return "buy"

    bearish_filter = (
        current_close < previous_close
        and current_close < current_open
        and previous_close < previous_open
    )
    if current_close < moving_average and below_count == confirm_bars and bearish_filter:
        return "sell"
    return None


class DualMovingAverageCrossoverScalpingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ price-to-SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 50
    confirm_bars: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageCrossoverScalpingStrategy(Strategy):
    """Trade confirmed price moves around one simple moving average.

    The FMZ title refers to dual moving averages, but its executable source
    compares the closing price with one SMA. Positions close on the first bar
    on the opposite side of that SMA. The source defines no stop-loss or
    take-profit order.

    Strategy Refactor V3: the source available-cash sizing (and its ``min_cash``
    balance guard) is replaced by the shared managed capital-fraction decision with
    the Runtime exposure snapshot; the current-equity cap now rejects entries after
    losses. V3 adds ``stop_loss_pct`` from the actual average entry price, checked on
    completed bars, with a persistent reduce-only exit latch.
    """

    def __init__(self, config: DualMovingAverageCrossoverScalpingStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._bars: deque[tuple[float, float]] = deque(maxlen=config.ma_length + 1)
        self._above_count = 0
        self._below_count = 0
        self._exit_pending = False
        self._deferred_entry = None

    def _validate_config(self) -> None:
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= float(self.config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        required = self.config.bar_type.spec.timedelta * (self.config.ma_length + 1)
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type:
            return

        self._record_bar(bar)
        if self.instrument is None:
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if len(self._bars) < self.config.ma_length + 1:
            return
        if self._has_pending():
            return

        closes = [close for _, close in self._bars]
        moving_average = simple_moving_average(closes, self.config.ma_length)
        current_open, current_close = self._bars[-1]
        previous_open, previous_close = self._bars[-2]

        # FMZ closes an existing position as soon as price moves across the SMA.
        if current_close < moving_average and is_long:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if current_close > moving_average and is_short:
            self.close_all_positions(instrument_id, reduce_only=True)
            return

        side = source_entry_side(
            current_open=current_open,
            current_close=current_close,
            previous_open=previous_open,
            previous_close=previous_close,
            moving_average=moving_average,
            above_count=self._above_count,
            below_count=self._below_count,
            confirm_bars=self.config.confirm_bars,
        )
        if side is not None and not is_long and not is_short:
            self._enter(side, current_close)

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        return _stop_breached(
            self._entry_reference(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _record_bar(self, bar: Bar) -> None:
        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        self._bars.append((current_open, current_close))
        if len(self._bars) < self.config.ma_length:
            return

        closes = [close for _, close in self._bars]
        moving_average = simple_moving_average(closes, self.config.ma_length)
        if current_close > moving_average:
            self._above_count += 1
            self._below_count = 0
        elif current_close < moving_average:
            self._below_count += 1
            self._above_count = 0
        else:
            self._above_count = 0
            self._below_count = 0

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _enter(self, side: str, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._bars.clear()
        self._above_count = 0
        self._below_count = 0
        self._exit_pending = False
        self._deferred_entry = None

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


def simple_moving_average(values: list[float], period: int) -> float:
    """Return the arithmetic mean of the final complete window."""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(values) < period:
        raise ValueError("values must contain at least one complete window")
    return sum(values[-period:]) / period


def ma_ratio_action(
    *,
    current_ma: float,
    previous_ma: float,
    is_long: bool,
    entry_ratio: float,
    exit_ratio: float,
) -> str | None:
    """Return ``enter_long``, ``exit_long``, or ``None`` for one source bar."""
    if current_ma <= 0.0 or previous_ma <= 0.0:
        return None
    ratio = current_ma / previous_ma
    if not is_long and ratio > entry_ratio:
        return "enter_long"
    if is_long and ratio < exit_ratio:
        return "exit_long"
    return None


STRATEGY_SLUG = "ma-single-moving-average-trend"


class MaSingleMovingAverageTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only single-MA trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 120
    entry_ratio: PositiveFloat = 1.000001
    exit_ratio: PositiveFloat = 0.999999
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MaSingleMovingAverageTrend(Strategy):
    """Follow the direction of one simple moving average with long positions only.

    The source's trailing percentage is inert and therefore intentionally does
    not create a stop. Its marketable price offsets are represented by market
    orders, preserving their immediate-entry and immediate-exit intent.

    Strategy Refactor V3: the source available-cash sizing (and its ``min_cash``
    balance guard) is replaced by the shared managed capital-fraction decision with
    the Runtime exposure snapshot (legacy ``notional_fraction`` 1.0 maps to
    ``order_fraction`` 1.0 at venue leverage 1 with envelope 1.0, so new entries are
    rejected while current equity is below initial capital). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage below the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.
    A position without a strategy position record (for example after a restart) is
    closed. Pending orders are still cancelled on the next bar, as in the source.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch; ``min_cash`` removed.
    """

    def __init__(self, config: MaSingleMovingAverageTrendConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        # The source waits for MA length plus three records before evaluating.
        self._closes: deque[float] = deque(maxlen=config.ma_length + 3)
        self._exit_pending = False

    def _validate_config(self) -> None:
        config = self.config
        if self.config.entry_ratio <= 1.0:
            raise ValueError("entry_ratio must be greater than 1")
        if self.config.exit_ratio >= 1.0:
            raise ValueError("exit_ratio must be less than 1")
        if self.config.exit_ratio >= self.config.entry_ratio:
            raise ValueError("exit_ratio must be less than entry_ratio")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required = self.config.bar_type.spec.timedelta * (self.config.ma_length + 3)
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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type:
            return

        self._closes.append(bar.close.as_double())
        if len(self._closes) < self.config.ma_length + 3 or self.instrument is None:
            return

        closes = list(self._closes)
        current_ma = simple_moving_average(closes, self.config.ma_length)
        previous_ma = simple_moving_average(closes[:-1], self.config.ma_length)
        kwargs = {
            "current_ma": current_ma,
            "previous_ma": previous_ma,
            "entry_ratio": float(self.config.entry_ratio),
            "exit_ratio": float(self.config.exit_ratio),
        }
        entry_signal = ma_ratio_action(is_long=False, **kwargs) == "enter_long"
        exit_signal = ma_ratio_action(is_long=True, **kwargs) == "exit_long"
        self._trade(bar, entry_signal, exit_signal)

    def _trade(self, bar: Bar, entry_signal: bool, exit_signal: bool) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            # Source behaviour: stale working orders are cancelled and the bar is skipped.
            self.cancel_all_orders(trade_id)
            return
        if in_position:
            if is_long and exit_signal:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_signal:
            self._enter(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Missing strategy position record or an unexpected short: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._closes.clear()

    def on_reset(self) -> None:
        self._closes.clear()
        self._exit_pending = False

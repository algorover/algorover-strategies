from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import median
from statistics import pstdev

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mongoose"


class MongooseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Daily momentum gated by a calm-volatility regime filter."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    momentum_lookback: PositiveInt = 21
    vol_period: PositiveInt = 14
    vol_median_period: PositiveInt = 60
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 70
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Mongoose(Strategy):
    """Volatility-regime-filtered daily time-series momentum.

    Realized volatility is the standard deviation of the last ``vol_period``
    daily returns. When it sits below its own ``vol_median_period``-day
    rolling median the market is considered orderly and the strategy holds
    the sign of the ``momentum_lookback``-day rate of change; when
    volatility rises above the median every exposure is flattened and the
    strategy waits in cash. Rebalancing happens once per completed signal
    bar with market orders.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    95% of equity maps to leverage 1 x order_fraction 0.95 with a 1.0 envelope,
    so entries are rejected once current equity falls below 95% of
    initial_capital). A side change closes reduce-only first and opens the new
    side only in ``on_position_closed`` once flat with nothing pending (no
    single netting flip order). V3 adds a ``stop_loss_pct`` loss exit from the
    actual average entry price (``avg_px_open``, so it survives a restart),
    checked on completed signal bars; the stop, and a net position without a
    strategy position record, close through a persistent exit latch (cancel
    orders, keep closing reduce-only until flat; no entry meanwhile).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    side changes, added percent stop and exit latch.
    """

    def __init__(self, config: MongooseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        history = max(config.momentum_lookback + 1, config.vol_period + 1)
        self._closes: deque[float] = deque(maxlen=history)
        self._vol_history: deque[float] = deque(maxlen=config.vol_median_period)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._append_close(data.close.as_double())

    def _append_close(self, close: float) -> None:
        self._closes.append(close)
        if len(self._closes) > self.config.vol_period:
            returns = []
            closes = list(self._closes)
            for prev, curr in zip(
                closes[-self.config.vol_period - 1 : -1],
                closes[-self.config.vol_period :],
            ):
                if prev != 0.0:
                    returns.append(curr / prev - 1.0)
            if len(returns) == self.config.vol_period:
                self._vol_history.append(pstdev(returns))

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        self._append_close(bar.close.as_double())
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if self._has_pending():
            return
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if self._stop_hit(bar.high.as_double(), bar.low.as_double(), entry, is_long=is_long):
                self._latch_exit(True)
                return
        if len(self._closes) < self._closes.maxlen:
            return
        if len(self._vol_history) < self._vol_history.maxlen:
            return

        target = self._target_side()
        if target is None:
            return
        self._rebalance(target, bar.close.as_double())

    def _target_side(self) -> int | None:
        closes = list(self._closes)
        oldest = closes[-self.config.momentum_lookback - 1]
        if oldest == 0.0:
            return None
        current_vol = self._vol_history[-1]
        if current_vol >= median(self._vol_history):
            return 0
        roc = closes[-1] / oldest - 1.0
        if roc > 0.0:
            return 1
        if roc < 0.0:
            return -1 if self.config.allow_short else 0
        return 0

    def _net_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.signed_qty for position in positions)

    def _rebalance(self, target_side: int, price: float) -> None:
        assert self.instrument is not None
        net = self._net_quantity()
        current_side = 0 if net == 0 else (1 if net > 0 else -1)
        if current_side == target_side:
            return
        if target_side == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if target_side > 0 else OrderSide.SELL
        self._open(side, price, close_first=current_side != 0, closing=False)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            ),
        )

    def _open(self, side: OrderSide, price: float, *, close_first: bool, closing: bool) -> None:
        if close_first or closing:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            if close_first:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._vol_history.clear()
        self._exit_pending = False
        self._deferred_entry = None

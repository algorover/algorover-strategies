from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "golden-cross-ma-risk-long"


def risk_size_multiplier(
    *, price: float, stop_distance: float, risk_percent: float, max_size_multiplier: float,
) -> float:
    """Return the source risk sizing as a bounded dimensionless multiplier.

    The source bought ``equity * risk% / stop_distance`` units, i.e. a notional of
    ``equity * (risk% / 100) * price / stop_distance``; the managed port applies that
    ratio to the order budget, capped at ``max_size_multiplier`` (0 when undefined).
    """
    if price <= 0.0 or stop_distance <= 0.0:
        return 0.0
    return min(risk_percent / 100.0 * price / stop_distance, max_size_multiplier)


class GoldenCrossMaRiskLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 50
    slow_length: PositiveInt = 200
    risk_percent: PositiveFloat = 2.5
    stop_below_ma_pct: PositiveFloat = 1.5
    max_size_multiplier: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class GoldenCrossMaRiskLong(Strategy):
    """Golden-cross long with risk-sized entries and MA exit.

    FMZ index 3162 (Adaptive-Risk-Management-Strategy-Based-on-Dual-Moving-Average-Golden-Cross.md).
    Executable Pine: ``crossover(ma50,ma200)`` long with qty ``riskAmount/stopDistance``
    where ``stopDistance = close - ma200 * 0.985`` (stop level is sizing-only, no
    ``strategy.exit``); ``strategy.close`` only when ``close < ma200``. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-13: removed MA stop-out exit; Pine uses 1.5%-below-MA only for sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source risk quantity becomes a bounded
    ``strategy_size_multiplier`` (``risk% x price / stop distance``, capped at
    ``max_size_multiplier``) on ``initial_capital x leverage x order_fraction``; the
    former balance-based ``notional_fraction`` fallback is removed. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage below the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending. A golden cross on
    the bar whose SMA exit closed the position opens only after the close is confirmed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing with bounded risk
    multiplier, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GoldenCrossMaRiskLongConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_size_multiplier > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_size_multiplier exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.risk_percent >= 100 or config.stop_below_ma_pct >= 100:
            raise ValueError("risk_percent and stop_below_ma_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[float, float] | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar.close.as_double())
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if state is None or self._has_pending():
            return

        golden_cross, slow_val = state
        close = bar.close.as_double()
        closing = False

        if is_long and close < slow_val:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True

        if golden_cross and not is_long:
            stop_loss = slow_val * (1.0 - float(self.config.stop_below_ma_pct) / 100.0)
            stop_distance = close - stop_loss
            if stop_distance > 0.0:
                if closing:
                    # Open only after the SMA exit is actually filled.
                    self._deferred_entry = (close, stop_distance)
                    return
                self._enter(close, stop_distance)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        price, stop_distance = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(price, stop_distance)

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
        """Check the loss exit from the actual average entry price (restart safe)."""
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, close: float) -> tuple[bool, float] | None:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not (self._fast.initialized and self._slow.initialized):
            return None
        fast_val = float(self._fast.value)
        slow_val = float(self._slow.value)
        golden_cross = False
        if prev_fast is not None and prev_slow is not None:
            golden_cross = prev_fast <= prev_slow and fast_val > slow_val
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        return golden_cross, slow_val

    def _enter(self, price: float, stop_distance: float) -> None:
        multiplier = risk_size_multiplier(
            price=price,
            stop_distance=stop_distance,
            risk_percent=float(self.config.risk_percent),
            max_size_multiplier=float(self.config.max_size_multiplier),
        )
        if multiplier <= 0.0:
            return
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False
        self._deferred_entry = None

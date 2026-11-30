from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


STRATEGY_SLUG = "roc-bb-cross-long-only"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RocBbCrossLongOnlyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_period: PositiveInt = 2
    bb_lower_length: PositiveInt = 18
    bb_lower_std_dev: PositiveFloat = 1.7
    bb_upper_length: PositiveInt = 21
    bb_upper_std_dev: PositiveFloat = 2.1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class RocBbCrossLongOnly(Strategy):
    """ROC crossover lower Bollinger band entry, upper band exit (long only).

    FMZ index 5222 (Adaptive-Momentum-Mean-Reversion-Crossover-Strategy.md).
    ROC of close crosses above lower BB of ROC for entry; crosses under upper
    BB of ROC for exit. Pine ``stdev`` uses population divisor n. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source has no loss exit, so ``stop_loss_pct`` closes when a
    completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits
    cancel open orders and latch reduce-only closes until actually flat with nothing
    pending (no entry on that path).
    """

    def __init__(self, config: RocBbCrossLongOnlyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._lower_sma = SimpleMovingAverage(int(config.bb_lower_length))
        self._upper_sma = SimpleMovingAverage(int(config.bb_upper_length))
        self._lower_roc_history: deque[float] = deque(maxlen=int(config.bb_lower_length))
        self._upper_roc_history: deque[float] = deque(maxlen=int(config.bb_upper_length))
        self._closes: deque[float] = deque(maxlen=int(config.roc_period) + 1)
        self._prev_roc: float | None = None
        self._prev_bb_lower: float | None = None
        self._prev_bb_upper: float | None = None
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
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(bar.low.as_double())
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                self._remember(state)
                return
            is_long = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        prior_roc = self._prev_roc
        prior_lower = self._prev_bb_lower
        prior_upper = self._prev_bb_upper
        roc = state["roc"]
        bb_lower = state["bb_lower"]
        bb_upper = state["bb_upper"]
        self._remember(state)

        if prior_roc is None or prior_lower is None or prior_upper is None:
            return

        if is_long and crossed_under(prior_roc, prior_upper, roc, bb_upper):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not is_long and crossed_over(prior_roc, prior_lower, roc, bb_lower):
            self._enter(OrderSide.BUY, close)

    def _remember(self, state: dict[str, float] | None) -> None:
        if state is None:
            return
        self._prev_roc = state["roc"]
        self._prev_bb_lower = state["bb_lower"]
        self._prev_bb_upper = state["bb_upper"]

    def _risk_exit_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        if len(self._closes) <= int(self.config.roc_period):
            return None
        base = self._closes[-int(self.config.roc_period) - 1]
        if base == 0.0:
            return None
        roc = (close - base) / base * 100.0

        self._lower_sma.update_raw(roc)
        self._lower_roc_history.append(roc)
        self._upper_sma.update_raw(roc)
        self._upper_roc_history.append(roc)
        if (
            not self._lower_sma.initialized
            or not self._upper_sma.initialized
            or len(self._lower_roc_history) < int(self.config.bb_lower_length)
            or len(self._upper_roc_history) < int(self.config.bb_upper_length)
        ):
            return None

        lower_std = pstdev(self._lower_roc_history)
        upper_std = pstdev(self._upper_roc_history)
        bb_lower = float(self._lower_sma.value) - float(self.config.bb_lower_std_dev) * lower_std
        bb_upper = float(self._upper_sma.value) + float(self.config.bb_upper_std_dev) * upper_std
        if not trade:
            return None
        return {"roc": roc, "bb_lower": bb_lower, "bb_upper": bb_upper}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lower_sma.reset()
        self._upper_sma.reset()
        self._lower_roc_history.clear()
        self._upper_roc_history.clear()
        self._prev_roc = None
        self._prev_bb_lower = None
        self._prev_bb_upper = None
        self._exit_pending = False
        self._deferred_entry = None

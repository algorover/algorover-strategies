from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "liquidity-weighted-ma-cross-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class LiquidityWeightedMaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    outlier_threshold: PositiveInt = 10
    fast_ma_length: PositiveInt = 50
    slow_ma_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LiquidityWeightedMaCrossLong(Strategy):
    """Liquidity-outlier anchored EMA crossover long-only.

    FMZ index 3498 (Liquidity-Weighted-Moving-Average-Momentum-Crossover-Strategy.md).
    Pine: liquidity = volume / abs(close-open); on ``crossover(liquidity, boundary)``
    store close; fast/slow EMA of that stored close; long on fast/slow cross up,
    ``strategy.close`` on cross down. Long-only in executable Pine. Backtest header
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces
    implicit full-equity sizing.

    Managed runtime contract: the long opening goes only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The added
    ``stop_loss_pct`` loss exit (not in the source) cancels open orders and closes
    reduce-only when a signal bar low breaches the percentage below the actual
    average entry price, latching until actually flat with nothing pending; no
    entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct and exit latch.
    """

    def __init__(self, config: LiquidityWeightedMaCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        threshold = int(config.outlier_threshold)
        self._liquidity_history: deque[float] = deque(maxlen=threshold)
        self._liquidity_ema: float | None = None
        self._last_liquidity_close: float | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_liquidity: float | None = None
        self._prev_boundary: float | None = None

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
        if state is None:
            return

        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        # Long-only: an unexpected net short is closed, never held.
        stop_hit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        fast = state["fast"]
        slow = state["slow"]
        prev_fast = state["prev_fast"]
        prev_slow = state["prev_slow"]

        sell = crossed_under(prev_fast, prev_slow, fast, slow)
        if sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        buy = crossed_over(prev_fast, prev_slow, fast, slow)
        if buy and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)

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

    def _stop_hit(self, low: float) -> bool:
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
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        move = abs(close - open_)
        liquidity = volume / move if move > 0.0 else 0.0

        self._liquidity_history.append(liquidity)
        self._liquidity_ema = ema_next(
            self._liquidity_ema,
            liquidity,
            int(self.config.outlier_threshold),
        )

        if len(self._liquidity_history) < int(self.config.outlier_threshold) or self._liquidity_ema is None:
            self._prev_liquidity = liquidity
            return None

        mean = sum(self._liquidity_history) / len(self._liquidity_history)
        variance = sum((x - mean) ** 2 for x in self._liquidity_history) / len(self._liquidity_history)
        boundary = self._liquidity_ema + math.sqrt(variance)

        prev_liq = self._prev_liquidity
        prev_boundary = self._prev_boundary
        if (
            prev_liq is not None
            and prev_boundary is not None
            and prev_liq <= prev_boundary
            and liquidity > boundary
        ):
            self._last_liquidity_close = close

        prev_fast = self._fast_ema
        prev_slow = self._slow_ema
        if self._last_liquidity_close is not None:
            anchor = self._last_liquidity_close
            self._fast_ema = ema_next(self._fast_ema, anchor, int(self.config.fast_ma_length))
            self._slow_ema = ema_next(self._slow_ema, anchor, int(self.config.slow_ma_length))

        self._prev_liquidity = liquidity
        self._prev_boundary = boundary

        if self._fast_ema is None or self._slow_ema is None or prev_fast is None or prev_slow is None:
            return None

        if not trade:
            return {
                "fast": float(self._fast_ema),
                "slow": float(self._slow_ema),
                "prev_fast": float(prev_fast),
                "prev_slow": float(prev_slow),
            }

        return {
            "fast": float(self._fast_ema),
            "slow": float(self._slow_ema),
            "prev_fast": float(prev_fast),
            "prev_slow": float(prev_slow),
        }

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._liquidity_history.clear()
        self._liquidity_ema = None
        self._last_liquidity_close = None
        self._fast_ema = None
        self._slow_ema = None
        self._prev_fast = None
        self._prev_slow = None
        self._prev_liquidity = None
        self._prev_boundary = None
        self._exit_pending = False

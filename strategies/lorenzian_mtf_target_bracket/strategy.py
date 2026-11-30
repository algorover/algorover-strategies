from __future__ import annotations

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

STRATEGY_SLUG = "lorenzian-mtf-target-bracket"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class LorenzianMtfTargetBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lorenzian_length: PositiveInt = 5
    lookback: PositiveInt = 3
    target_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LorenzianMtfTargetBracket(Strategy):
    """Lorenzian classification line cross with lookback confirm and target bracket.

    FMZ index 3497 (Lorenzian-Classification-Multi-Timeframe-Target-Strategy.md).
    Bar-computable triple-EMA Lorenzian line (not kNN ML). Pine: buy on
    ``crossover(close, lorenzian)`` with ``lowest(low, lookback) < lorenzian[lookback]``;
    sell symmetric. Exit at ``target_pct`` profit or symmetric stop on bar high/low.
    Chart and ``request.security`` HTF are both daily in source — single daily
    series used. Unused ``threshold`` input omitted.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The symmetric bracket is rebuilt
    every bar from the actual average entry price of the cached position (restart-safe)
    and checked on completed bars after the fill (the former same-bar recheck against
    the signal close is dropped); a breach cancels open orders and closes reduce-only
    through a persistent latch until actually flat with nothing pending, with no entry
    on that path. An opposite signal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets,
    exit latch and close-then-open flip.
    """

    def __init__(self, config: LorenzianMtfTargetBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.target_pct < 100.0:
            raise ValueError("target_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._ema3: float | None = None
        self._abs_d_ema: float | None = None
        self._prev_close: float | None = None
        self._prev_lorenzian: float | None = None
        self._lorenzian_history: deque[float] = deque(maxlen=int(config.lookback) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.lookback))
        self._highs: deque[float] = deque(maxlen=int(config.lookback))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        if buy_signal and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif sell_signal and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Symmetric target/stop from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.target_pct)
        up = high * 100.0 >= entry * (100.0 + pct)
        down = low * 100.0 <= entry * (100.0 - pct)
        return up or down

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        """Update the Lorenzian state; return (buy, sell) once warm (always False when not trading)."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ap = (high + low + close) / 3.0
        length = int(self.config.lorenzian_length)
        lookback = int(self.config.lookback)

        self._ema1 = ema_next(self._ema1, ap, length)
        self._ema2 = ema_next(self._ema2, self._ema1, length)
        self._ema3 = ema_next(self._ema3, self._ema2, length)

        d = self._ema1 - self._ema2
        self._abs_d_ema = ema_next(self._abs_d_ema, abs(d), length)
        if self._abs_d_ema is None or self._abs_d_ema <= 0.0:
            return None

        ci = d / (0.015 * self._abs_d_ema) * 100.0
        lorenzian = self._ema3 + ci
        prev_close = self._prev_close
        prev_lorenzian = self._prev_lorenzian

        self._lows.append(low)
        self._highs.append(high)
        self._lorenzian_history.append(lorenzian)
        self._prev_close = close
        self._prev_lorenzian = lorenzian

        if not trade or prev_close is None or prev_lorenzian is None:
            return False, False
        if len(self._lows) < lookback or len(self._lorenzian_history) <= lookback:
            return False, False

        lorenzian_lb = self._lorenzian_history[-(lookback + 1)]
        cross_up = crossed_over(prev_close, prev_lorenzian, close, lorenzian)
        cross_dn = crossed_under(prev_close, prev_lorenzian, close, lorenzian)
        opposite_long = min(self._lows) < lorenzian_lb
        opposite_short = max(self._highs) > lorenzian_lb
        return cross_up and opposite_long, cross_dn and opposite_short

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema1 = None
        self._ema2 = None
        self._ema3 = None
        self._abs_d_ema = None
        self._prev_close = None
        self._prev_lorenzian = None
        self._lorenzian_history.clear()
        self._lows.clear()
        self._highs.clear()
        self._exit_pending = False
        self._deferred_entry = None

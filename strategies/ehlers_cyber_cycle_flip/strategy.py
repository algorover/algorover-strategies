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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ehlers-cyber-cycle-flip"


class EhlersCyberCycleFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    alpha: PositiveFloat = 0.07
    lag: PositiveInt = 9
    opposite_trade: bool = True
    loss_bars: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EhlersCyberCycleFlip(Strategy):
    """Ehlers cyber cycle signal cross flips with optional inversion and loss exit.

    FMZ index 3043 (Signal-Smoothing-Ehlers-Cyber-Cycle-Strategy.md). Executable Pine
    uses hl2 source, 4-bar smooth, cyber-cycle recursion after bar 7, and EMA signal
    with ``alpha2 = 1/(lag+1)``. Default ``oppositeTrade=true`` inverts crosses:
    long on ``crossunder(signal, signal[1])``, short on ``crossover``. Closes all when
    ``strategy.openprofit < 0`` and ``barsSinceEntry > 8``. Backtest header
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. A flip
    closes the open position reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. The source timed loss
    close is kept; the added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry, then latches (cancel orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersCyberCycleFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hl2: deque[float] = deque(maxlen=4)
        self._smooth: deque[float] = deque(maxlen=3)
        self._cycle: float | None = None
        self._cycle_history: deque[float | None] = deque(maxlen=8)
        self._signal: float | None = None
        self._prev_signal: float | None = None
        self._prev_signal2: float | None = None
        self._bars_since_entry = 0
        self._bar_count = 0
        self._exit_pending = False
        self._deferred_entry = None
        self._alpha2 = 1.0 / (int(config.lag) + 1.0)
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prior_signal = self._prev_signal
        prior_signal2 = self._prev_signal2
        signal = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if (
            signal is None
            or prior_signal is None
            or prior_signal2 is None
            or self._has_pending()
        ):
            return

        flat = not in_position
        if flat:
            self._bars_since_entry = 0
        else:
            self._bars_since_entry += 1

        if (
            self._bars_since_entry > int(self.config.loss_bars)
            and self._open_profit() < 0.0
            and not flat
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars_since_entry = 0
            return

        cross_up = crossed_over(prior_signal2, prior_signal, signal, prior_signal)
        cross_down = crossed_under(prior_signal2, prior_signal, signal, prior_signal)
        invert = self.config.opposite_trade
        long_sig = (cross_up and not invert) or (invert and cross_down)
        short_sig = (cross_down and not invert) or (invert and cross_up)
        if not (long_sig or short_sig):
            return
        self._bars_since_entry = 0
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2 = (high + low) / 2.0
        self._hl2.append(hl2)
        if len(self._hl2) < 4:
            return None
        hl2s = list(self._hl2)
        smooth = (hl2s[0] + 2.0 * hl2s[1] + 2.0 * hl2s[2] + hl2s[3]) / 6.0
        self._smooth.append(smooth)
        alpha = float(self.config.alpha)
        cycle_prev = self._cycle
        self._bar_count += 1
        if self._bar_count < 8:
            src_vals = hl2s[-3:]
            self._cycle = (src_vals[-1] - 2.0 * src_vals[-2] + src_vals[-3]) / 4.0
        elif len(self._smooth) >= 3 and cycle_prev is not None and len(self._cycle_history) >= 2:
            sm = list(self._smooth)
            cycle_old = self._cycle_history[-2]
            if cycle_old is not None:
                self._cycle = (
                    (1.0 - 0.5 * alpha) ** 2 * (sm[-1] - 2.0 * sm[-2] + sm[-3])
                    + 2.0 * (1.0 - alpha) * cycle_prev
                    - (1.0 - alpha) ** 2 * cycle_old
                )
        self._cycle_history.append(self._cycle)
        if self._cycle is None:
            return None
        prev_signal_val = self._signal if self._signal is not None else self._cycle
        self._prev_signal2 = self._prev_signal
        self._prev_signal = self._signal
        self._signal = self._alpha2 * self._cycle + (1.0 - self._alpha2) * prev_signal_val
        return self._signal

    def _open_profit(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(float(position.unrealized_pnl(self.cache)) for position in positions)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hl2.clear()
        self._smooth.clear()
        self._cycle = None
        self._cycle_history.clear()
        self._signal = None
        self._prev_signal = None
        self._prev_signal2 = None
        self._bars_since_entry = 0
        self._bar_count = 0
        self._exit_pending = False
        self._deferred_entry = None

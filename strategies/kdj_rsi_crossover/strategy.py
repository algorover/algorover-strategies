from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SignalDirection = Literal["long", "short"]
STRATEGY_SLUG = "kdj-rsi-crossover"


def signal_direction(
    *,
    kdj_cross_up: bool,
    kdj_cross_down: bool,
    rsi_cross_up: bool,
    rsi_cross_down: bool,
    rsi_fast: float,
    rsi_mid: float,
    long_rsi_ceiling: float,
    short_rsi_floor: float,
) -> SignalDirection | None:
    """Return the Pine entry direction, with the later short entry taking priority."""
    long_signal = (
        (kdj_cross_up and rsi_fast > rsi_mid)
        or (kdj_cross_up and rsi_cross_up)
        or (rsi_cross_up and rsi_fast < long_rsi_ceiling)
    )
    short_signal = (
        (kdj_cross_down and rsi_fast < rsi_mid)
        or (kdj_cross_down and rsi_cross_down)
        or (rsi_cross_down and rsi_fast > short_rsi_floor)
    )
    if short_signal:
        return "short"
    if long_signal:
        return "long"
    return None


class KdjRsiCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Source inputs plus managed sizing and an added percent loss exit.

    ``initial_capital * leverage * order_fraction`` replaces the legacy 30%
    ``notional_fraction`` of account balance.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    kdj_length: PositiveInt = 9
    signal_length: PositiveInt = 3
    rsi_fast_length: PositiveInt = 6
    rsi_mid_length: PositiveInt = 12
    rsi_slow_length: PositiveInt = 24
    long_rsi_ceiling: PositiveFloat = 40.0
    short_rsi_floor: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KdjRsiCrossover(Strategy):
    """KDJ and RSI crossover strategy migrated from FMZ strategy 433394.

    The source uses daily bars and submits a long or short entry on the close of
    a qualifying bar. An entry in the opposite direction reverses the current
    net position: the old side is closed reduce-only first and the new side is
    opened only once the account is flat with no pending orders. The source has
    no stop loss; an added ``stop_loss_pct`` stop from the actual average fill
    latches a reduce-only exit until flat.
    """

    def __init__(self, config: KdjRsiCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.long_rsi_ceiling >= config.short_rsi_floor:
            raise ValueError("long_rsi_ceiling must be less than short_rsi_floor")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.kdj_length))
        self._lows: deque[float] = deque(maxlen=int(config.kdj_length))
        self._kdj_k: float | None = None
        self._kdj_d: float | None = None
        self._prev_kdj_k: float | None = None
        self._prev_kdj_j: float | None = None
        self._rsi_fast = RelativeStrengthIndex(
            int(config.rsi_fast_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_mid = RelativeStrengthIndex(
            int(config.rsi_mid_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_slow = RelativeStrengthIndex(
            int(config.rsi_slow_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._prev_rsi_fast: float | None = None
        self._prev_rsi_slow: float | None = None
        self._exit_pending = False
        self._pending_reversal: SignalDirection | None = None
        self._last_close: float | None = None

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
        direction = self._advance(bar, trade=True)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before signal and pending-order checks.
        if self._exit_pending or self._stop_breached(
            bar.high.as_double(), bar.low.as_double(), side,
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = None
        if direction is None or self._has_pending():
            return

        if (direction == "long" and side == 1) or (direction == "short" and side == -1):
            return
        if side != 0:
            # Close-then-open reversal: the opening is sized only once flat.
            self._pending_reversal = direction
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = None
        self._enter(OrderSide.BUY if direction == "long" else OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close left the account flat."""
        direction = self._pending_reversal
        if direction is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(OrderSide.BUY if direction == "long" else OrderSide.SELL, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, high: float, low: float, side: int) -> bool:
        """Return whether the completed bar traded through the stop from the actual fill."""
        if side == 0:
            return False
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> SignalDirection | None:
        close = bar.close.as_double()
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._rsi_fast.update_raw(close)
        self._rsi_mid.update_raw(close)
        self._rsi_slow.update_raw(close)

        current_k = current_j = None
        if len(self._highs) == int(self.config.kdj_length):
            highest = max(self._highs)
            lowest = min(self._lows)
            if highest != lowest:
                rsv = 100.0 * (close - lowest) / (highest - lowest)
                divisor = float(self.config.signal_length)
                previous_k = self._kdj_k or 0.0
                self._kdj_k = (rsv + (divisor - 1.0) * previous_k) / divisor
                previous_d = self._kdj_d or 0.0
                self._kdj_d = (self._kdj_k + (divisor - 1.0) * previous_d) / divisor
                current_k = self._kdj_k
                current_j = 3.0 * self._kdj_k - 2.0 * self._kdj_d
            else:
                # Pine propagates an undefined RSV through both recursive averages.
                self._kdj_k = None
                self._kdj_d = None
                self._prev_kdj_k = None
                self._prev_kdj_j = None

        direction = None
        rsi_ready = self._rsi_fast.initialized and self._rsi_mid.initialized and self._rsi_slow.initialized
        if (
            trade
            and rsi_ready
            and current_k is not None
            and current_j is not None
            and self._prev_kdj_k is not None
            and self._prev_kdj_j is not None
            and self._prev_rsi_fast is not None
            and self._prev_rsi_slow is not None
        ):
            rsi_fast = float(self._rsi_fast.value)
            rsi_mid = float(self._rsi_mid.value)
            rsi_slow = float(self._rsi_slow.value)
            direction = signal_direction(
                kdj_cross_up=self._prev_kdj_j <= self._prev_kdj_k and current_j > current_k,
                kdj_cross_down=self._prev_kdj_j >= self._prev_kdj_k and current_j < current_k,
                rsi_cross_up=self._prev_rsi_fast <= self._prev_rsi_slow and rsi_fast > rsi_slow,
                rsi_cross_down=self._prev_rsi_fast >= self._prev_rsi_slow and rsi_fast < rsi_slow,
                rsi_fast=rsi_fast,
                rsi_mid=rsi_mid,
                long_rsi_ceiling=float(self.config.long_rsi_ceiling),
                short_rsi_floor=float(self.config.short_rsi_floor),
            )

        if current_k is not None and current_j is not None:
            self._prev_kdj_k = current_k
            self._prev_kdj_j = current_j
        if self._rsi_fast.initialized and self._rsi_slow.initialized:
            self._prev_rsi_fast = float(self._rsi_fast.value)
            self._prev_rsi_slow = float(self._rsi_slow.value)
        return direction

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                    reduce_only=False,
                ),
            )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._kdj_k = None
        self._kdj_d = None
        self._prev_kdj_k = None
        self._prev_kdj_j = None
        self._rsi_fast.reset()
        self._rsi_mid.reset()
        self._rsi_slow.reset()
        self._prev_rsi_fast = None
        self._prev_rsi_slow = None
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None

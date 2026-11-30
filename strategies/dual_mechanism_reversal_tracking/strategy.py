from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-mechanism-reversal-tracking"


class DualMechanismSignalState:
    """Reproduce the persistent 123 reversal and positive-volume-index states."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        ema_length: int,
    ) -> None:
        if min(length, k_smoothing, d_length, ema_length) <= 0:
            raise ValueError("indicator lengths must be positive")
        if level <= 0:
            raise ValueError("stochastic level must be positive")
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.ema_length = ema_length
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.closes: deque[float] = deque(maxlen=max(length, 3))
        self.raw_stochastics: deque[float] = deque(maxlen=k_smoothing)
        self.fast_stochastics: deque[float] = deque(maxlen=d_length)
        self.reversal_position = 0
        self.pvi_position = 0
        self.pvi = 0.0
        self.pvi_ema: float | None = None
        self.previous_close: float | None = None
        self.previous_volume: float | None = None

    @staticmethod
    def next_reversal_position(
        *,
        close_two_ago: float,
        previous_close: float,
        close: float,
        fast: float,
        slow: float,
        level: float,
        previous_position: int,
    ) -> int:
        """Return Pine's persistent 123 reversal position for one completed bar."""
        if close_two_ago < previous_close < close and fast < slow and fast > level:
            return 1
        if close_two_ago > previous_close > close and fast > slow and fast < level:
            return -1
        return previous_position

    @staticmethod
    def combine_positions(reversal_position: int, pvi_position: int) -> str:
        """Map agreeing indicator positions to an entry side and disagreement to flat."""
        if reversal_position == 1 and pvi_position == 1:
            return "LONG"
        if reversal_position == -1 and pvi_position == -1:
            return "SHORT"
        return "FLAT"

    def update(self, *, high: float, low: float, close: float, volume: float) -> str:
        """Add a completed source bar and return LONG, SHORT, or FLAT."""
        if min(high, low, close) <= 0 or high < low or not low <= close <= high:
            raise ValueError("bar prices must be positive and internally consistent")
        if volume < 0:
            raise ValueError("bar volume must be non-negative")

        old_closes = tuple(self.closes)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        fast, slow = self._update_stochastic(close)
        if len(old_closes) >= 2 and fast is not None and slow is not None:
            self.reversal_position = self.next_reversal_position(
                close_two_ago=old_closes[-2],
                previous_close=old_closes[-1],
                close=close,
                fast=fast,
                slow=slow,
                level=self.level,
                previous_position=self.reversal_position,
            )

        self._update_pvi(close, volume)
        self.previous_close = close
        self.previous_volume = volume
        return self.combine_positions(self.reversal_position, self.pvi_position)

    def _update_stochastic(self, close: float) -> tuple[float | None, float | None]:
        if len(self.highs) < self.length:
            return None, None
        highest = max(self.highs)
        lowest = min(self.lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self.raw_stochastics.append(raw)
        if len(self.raw_stochastics) < self.k_smoothing:
            return None, None
        fast = sum(self.raw_stochastics) / self.k_smoothing
        self.fast_stochastics.append(fast)
        if len(self.fast_stochastics) < self.d_length:
            return fast, None
        return fast, sum(self.fast_stochastics) / self.d_length

    def _update_pvi(self, close: float, volume: float) -> None:
        if self.previous_close is not None and self.previous_volume is not None:
            if volume > self.previous_volume:
                self.pvi += 100.0 * (close - self.previous_close) / self.previous_close
        if self.pvi_ema is None:
            self.pvi_ema = self.pvi
        else:
            alpha = 2.0 / (self.ema_length + 1.0)
            self.pvi_ema = alpha * self.pvi + (1.0 - alpha) * self.pvi_ema
        if self.pvi > self.pvi_ema:
            self.pvi_position = 1
        elif self.pvi < self.pvi_ema:
            self.pvi_position = -1

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.raw_stochastics.clear()
        self.fast_stochastics.clear()
        self.reversal_position = 0
        self.pvi_position = 0
        self.pvi = 0.0
        self.pvi_ema = None
        self.previous_close = None
        self.previous_volume = None


class DualMechanismReversalTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 437780 inputs and execution settings for daily source bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    ema_length: PositiveInt = 255
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 300
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class DualMechanismReversalTracking(Strategy):
    """Trade only when the source reversal and volume mechanisms agree.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-unit order maps to ``order_fraction``).
    An opposite signal cancels open orders, closes the position reduce-only and defers the
    new entry until ``on_position_closed`` proves the account flat with no pending orders;
    the legacy double-quantity netting reversal is gone. The added ``stop_loss_pct`` loss
    exit closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until the combined signal changes.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMechanismReversalTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = DualMechanismSignalState(
            length=config.length,
            k_smoothing=config.k_smoothing,
            d_length=config.d_length,
            level=config.level,
            ema_length=config.ema_length,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_action: str | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        action = self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._blocked_action is not None and action != self._blocked_action:
            self._blocked_action = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_action = "LONG" if is_long else "SHORT"
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return
        if action == "FLAT":
            if in_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (action == "LONG" and is_long) or (action == "SHORT" and is_short):
            return
        if action == self._blocked_action:
            return
        side = OrderSide.BUY if action == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _enter(self, order_side: OrderSide, price: float) -> None:
        """Submit one managed opening order from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
                reduce_only=False,
            )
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_action = None

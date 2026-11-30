from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-driver-quantized-reversal-tracking"


class _Reversal123State:
    """Maintain the sticky 123 reversal state from the executable Pine source."""

    def __init__(self, level: float) -> None:
        self.level = level
        self.closes: deque[float] = deque(maxlen=3)
        self.position = 0

    def update(self, close: float, fast: float, slow: float) -> int:
        self.closes.append(close)
        if len(self.closes) < 3:
            return self.position
        current, previous, older = self.closes[-1], self.closes[-2], self.closes[-3]
        if older < previous and current > previous and fast < slow and fast > self.level:
            self.position = 1
        elif older > previous and current < previous and fast > slow and fast < self.level:
            self.position = -1
        return self.position

    def reset(self) -> None:
        self.closes.clear()
        self.position = 0


class _KamaState:
    """Calculate the source KAMA recurrence and its sticky directional state."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._noise: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.position = 0
        self.initialized = False

    def update(self, close: float) -> int:
        previous_close = self._closes[-1] if self._closes else None
        if previous_close is not None:
            self._noise.append(abs(close - previous_close))
        self._closes.append(close)
        if len(self._closes) < self.length + 1 or len(self._noise) < self.length:
            return self.position

        signal = abs(close - self._closes[0])
        noise = sum(self._noise)
        efficiency_ratio = signal / noise if noise != 0.0 else 0.0
        smoothing = (efficiency_ratio * (0.666 - 0.0645) + 0.0645) ** 2
        self.value += smoothing * (close - self.value)
        if previous_close is not None and previous_close > self.value:
            self.position = 1
        elif previous_close is not None and previous_close < self.value:
            self.position = -1
        self.initialized = True
        return self.position

    def reset(self) -> None:
        self._closes.clear()
        self._noise.clear()
        self.value = 0.0
        self.position = 0
        self.initialized = False


class DualDriverQuantizedReversalTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 1
    stoch_d_length: PositiveInt = 3
    stoch_level: PositiveFloat = 50.0
    kama_length: PositiveInt = 21
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class DualDriverQuantizedReversalTracking(Strategy):
    """FMZ 441959 agreement strategy combining 123 reversal and KAMA states.

    Agreement enters or maintains the matching direction. Disagreement produces
    a neutral signal and closes any position. The source has no stop-loss or
    take-profit rule and reverses direction only when the outer flag is enabled.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the former fixed ``trade_size`` maps to
    ``order_fraction``). An opposite signal closes reduce-only first; the new entry
    is deferred to ``on_position_closed`` and opens only once flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches that percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending; the same-side signal must switch off before that side can
    be entered again.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualDriverQuantizedReversalTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.stoch_d_length),
            int(config.stoch_k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._reversal = _Reversal123State(float(config.stoch_level))
        self._kama = _KamaState(int(config.kama_length))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._stopped_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        ready = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if stop_hit:
            self._stopped_side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not ready:
            return
        signal = self._combined_signal()
        if (self._stopped_side == OrderSide.BUY and signal != 1) or (
            self._stopped_side == OrderSide.SELL and signal != -1
        ):
            self._stopped_side = None
        if self._has_pending_orders():
            return

        if signal == 0:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return

        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if side == self._stopped_side:
            return
        self._enter(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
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

    def _advance(self, bar: Bar) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._stoch.update_raw(high, low, close)
        self._kama.update(close)
        if not self._stoch.initialized:
            return False
        self._reversal.update(close, self._stoch.value_k, self._stoch.value_d)
        return self._kama.initialized

    def _combined_signal(self) -> int:
        signal = 0
        if self._reversal.position == 1 and self._kama.position == 1:
            signal = 1
        elif self._reversal.position == -1 and self._kama.position == -1:
            signal = -1
        return -signal if self.config.reverse else signal

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._stoch.reset()
        self._reversal.reset()
        self._kama.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._stopped_side = None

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-indicator-slight-reversal"


class DualIndicatorSlightReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    r_length: PositiveInt = 32
    s_length: PositiveInt = 5
    u_length: PositiveInt = 5
    smooth_length: PositiveInt = 3
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _RollingSma:
    """Incremental simple moving average with Pine-style readiness."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.length:
            return None
        return sum(self.values) / self.length

    def reset(self) -> None:
        self.values.clear()


class _Ema:
    """EMA seeded by the first complete simple average."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 2.0 / (length + 1.0)
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class DualIndicatorSlightReversal(Strategy):
    """Combine the persistent 123 reversal and Ergodic MDI directions.

    The FMZ source enters only when both component directions agree and closes
    whenever they disagree. ``smooth_length`` is retained because it is an FMZ
    input, although the original Pine function never references that argument.
    """

    def __init__(self, config: DualIndicatorSlightReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.level > 100.0:
            raise ValueError("level must be <= 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.length))
        self._lows: deque[float] = deque(maxlen=int(config.length))
        self._closes: deque[float] = deque(maxlen=3)
        self._k_sma = _RollingSma(int(config.k_smoothing))
        self._d_sma = _RollingSma(int(config.d_length))
        self._price_ema = _Ema(int(config.r_length))
        self._mdi_ema_s = _Ema(int(config.s_length))
        self._mdi_ema_u = _Ema(int(config.u_length))
        self._signal_ema = _Ema(int(config.u_length))
        self._reversal_position = 0
        self._emdi_position = 0
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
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
            self._advance_values(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance_values(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if self.config.reverse:
            signal = -signal
        close = bar.close.as_double()
        self._last_close = close
        # A deferred reversal belongs only to the bar that produced it.
        self._pending_entry = None
        side = self._current_side()
        # Risk exit runs before the pending-order check and the signal.
        if self._exit_pending or self._stop_breached(bar, side):
            if self._latch_exit(side != 0):
                return
            side = 0
        if self._has_pending():
            return

        if signal == 0:
            if side != 0:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal == side:
            return
        order_side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if side != 0:
            # Close-then-open reversal: never open while the opposite side is live.
            self._pending_entry = order_side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(order_side, close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_breached(self, bar: Bar, side: int) -> bool:
        """Return whether the completed bar breached the percent stop from the average fill."""
        if side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        average = float(positions[0].avg_px_open)
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and reduce-only close; return True while the exit is in progress."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only when flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_entry = None
        self._enter(side, self._last_close)

    def _advance_values(self, high: float, low: float, close: float) -> int:
        """Advance both FMZ components and return -1, 0, or 1."""
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        fast: float | None = None
        slow: float | None = None
        if len(self._highs) == int(self.config.length):
            lowest = min(self._lows)
            price_range = max(self._highs) - lowest
            raw_k = 0.0 if price_range == 0.0 else 100.0 * (close - lowest) / price_range
            fast = self._k_sma.update(raw_k)
            if fast is not None:
                slow = self._d_sma.update(fast)

        if len(self._closes) == 3 and fast is not None and slow is not None:
            close_2, close_1, current = self._closes
            if close_2 < close_1 and current > close_1 and fast < slow and fast > self.config.level:
                self._reversal_position = 1
            elif close_2 > close_1 and current < close_1 and fast > slow and fast < self.config.level:
                self._reversal_position = -1

        price_ema = self._price_ema.update(close)
        if price_ema is not None:
            mdi_s = self._mdi_ema_s.update(close - price_ema)
            if mdi_s is not None:
                mdi_u = self._mdi_ema_u.update(mdi_s)
                if mdi_u is not None:
                    signal = self._signal_ema.update(mdi_u)
                    if signal is not None:
                        if mdi_u > signal:
                            self._emdi_position = 1
                        elif mdi_u < signal:
                            self._emdi_position = -1

        return self._combine_positions(self._reversal_position, self._emdi_position)

    @staticmethod
    def _combine_positions(reversal_position: int, emdi_position: int) -> int:
        """Return the shared direction, or flat when component states differ."""
        return reversal_position if reversal_position == emdi_position else 0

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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._k_sma.reset()
        self._d_sma.reset()
        self._price_ema.reset()
        self._mdi_ema_s.reset()
        self._mdi_ema_u.reset()
        self._signal_ema.reset()
        self._reversal_position = 0
        self._emdi_position = 0
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None

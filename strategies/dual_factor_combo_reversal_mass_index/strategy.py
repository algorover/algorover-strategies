from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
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

STRATEGY_SLUG = "dual-factor-combo-reversal-mass-index"


class DualFactorComboReversalMassIndexConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    mass_ema_length: PositiveInt = 9
    mass_sum_length: PositiveInt = 25
    mass_trigger: PositiveFloat = 26.5
    reverse: bool = False
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _SignalState:
    """Reproduce the persistent Pine factor states and their strict combination."""

    def __init__(
        self,
        *,
        stoch_length: int,
        k_smoothing: int,
        d_length: int,
        reversal_level: float,
        mass_ema_length: int,
        mass_sum_length: int,
        mass_trigger: float,
        reverse: bool,
    ) -> None:
        self.stoch_length = stoch_length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.reversal_level = reversal_level
        self.mass_ema_length = mass_ema_length
        self.mass_sum_length = mass_sum_length
        self.mass_trigger = mass_trigger
        self.reverse = reverse
        self._highs: deque[float] = deque(maxlen=stoch_length)
        self._lows: deque[float] = deque(maxlen=stoch_length)
        self._closes: deque[float] = deque(maxlen=3)
        self._raw_k: deque[float] = deque(maxlen=k_smoothing)
        self._fast_k: deque[float] = deque(maxlen=d_length)
        self._mass_ratios: deque[float] = deque(maxlen=mass_sum_length)
        self._range_ema: float | None = None
        self._smooth_range_ema: float | None = None
        self.reversal_position = 0
        self.mass_position = 0

    def update(self, high: float, low: float, close: float) -> int:
        self._update_reversal(high, low, close)
        self._update_mass(high - low)
        return self.combine(self.reversal_position, self.mass_position, self.reverse)

    @staticmethod
    def combine(reversal_position: int, mass_position: int, reverse: bool) -> int:
        position = reversal_position if reversal_position == mass_position else 0
        return -position if reverse else position

    def _update_reversal(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) < self.stoch_length:
            return

        highest = max(self._highs)
        lowest = min(self._lows)
        raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_k.append(raw_k)
        if len(self._raw_k) < self.k_smoothing:
            return
        fast_k = sum(self._raw_k) / len(self._raw_k)
        self._fast_k.append(fast_k)
        if len(self._fast_k) < self.d_length or len(self._closes) < 3:
            return

        slow_k = sum(self._fast_k) / len(self._fast_k)
        older, previous, current = self._closes
        if older < previous and current > previous and fast_k < slow_k and fast_k > self.reversal_level:
            self.reversal_position = 1
        elif older > previous and current < previous and fast_k > slow_k and fast_k < self.reversal_level:
            self.reversal_position = -1

    def _update_mass(self, price_range: float) -> None:
        alpha = 2.0 / (self.mass_ema_length + 1.0)
        if self._range_ema is None:
            self._range_ema = price_range
        else:
            self._range_ema += alpha * (price_range - self._range_ema)
        if self._smooth_range_ema is None:
            self._smooth_range_ema = self._range_ema
        else:
            self._smooth_range_ema += alpha * (self._range_ema - self._smooth_range_ema)

        ratio = self._range_ema / self._smooth_range_ema if self._smooth_range_ema != 0.0 else 0.0
        self._mass_ratios.append(ratio)
        if len(self._mass_ratios) < self.mass_sum_length:
            return
        mass_index = sum(self._mass_ratios)
        if mass_index > self.mass_trigger:
            self.mass_position = -1
        elif mass_index < self.mass_trigger:
            self.mass_position = 1

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k.clear()
        self._fast_k.clear()
        self._mass_ratios.clear()
        self._range_ema = None
        self._smooth_range_ema = None
        self.reversal_position = 0
        self.mass_position = 0


class DualFactorComboReversalMassIndex(Strategy):
    """Trade only when the 123 reversal and Mass Index factor states agree.

    The port preserves FMZ strategy 436623 bar-close market entries, persistent
    factor states, optional direction reversal, and immediate flattening when
    the two factors no longer agree. The source defines no stop-loss or
    take-profit orders.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). An opposite stance closes the open position reduce-only first; the new side opens only in
    ``on_position_closed`` once the account is flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. After a loss exit, re-entry in the stopped direction waits until the stance changes.
    """

    def __init__(self, config: DualFactorComboReversalMassIndexConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._stopped_side = 0
        self._signals = _SignalState(
            stoch_length=int(config.stoch_length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            reversal_level=float(config.reversal_level),
            mass_ema_length=int(config.mass_ema_length),
            mass_sum_length=int(config.mass_sum_length),
            mass_trigger=float(config.mass_trigger),
            reverse=bool(config.reverse),
        )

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
        signal = self._advance(bar)
        if self._risk_exit_active(bar) or self._has_pending():
            return
        self._rebalance(signal, bar.close.as_double())

    def _advance(self, bar: Bar) -> int:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _rebalance(self, desired: int, close: float) -> None:
        """Target stance: 0 flattens; an opposite side closes first and opens on close."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired != self._stopped_side:
            self._stopped_side = 0
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        if desired == self._stopped_side:
            # No re-entry into the stopped direction until the stance changes.
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Apply the loss exit and the persistent exit latch; True while exiting."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._stopped_side = 1 if is_long else -1
            self._exit_pending = True
        if not self._exit_pending:
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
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
        """Completed-bar loss check against the actual average fill (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it unprotected.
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

    def on_position_closed(self, event) -> None:
        """Open a deferred flip only once actually flat with no pending orders."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
                ),
            )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assumes flat."""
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
        self._exit_pending = False
        self._deferred_entry = None
        self._stopped_side = 0
        self._signals.reset()

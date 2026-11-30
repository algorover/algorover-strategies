"""Kumo breakout and moving-average reversal strategy on hourly bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover_signal(
    *,
    close: float,
    cloud_top: float | None,
    fast_sma: float | None,
    slow_sma: float | None,
    previous_close: float | None,
    previous_cloud_top: float | None,
    previous_fast_sma: float | None,
    previous_slow_sma: float | None,
) -> str | None:
    """Return the source entry direction from two completed-bar crossovers.

    The Pine source submits the short entry after the long entry. When both
    crossovers occur on one bar, returning SHORT preserves that final intent.
    """
    long_cross = (
        cloud_top is not None
        and previous_close is not None
        and previous_cloud_top is not None
        and close > cloud_top
        and previous_close <= previous_cloud_top
    )
    short_cross = (
        fast_sma is not None
        and slow_sma is not None
        and previous_fast_sma is not None
        and previous_slow_sma is not None
        and fast_sma < slow_sma
        and previous_fast_sma >= previous_slow_sma
    )
    if short_cross:
        return "SHORT"
    if long_cross:
        return "LONG"
    return None


class _SignalState:
    """Maintain rolling source series and return one completed-bar signal."""

    def __init__(
        self,
        tenkan_period: int,
        kijun_period: int,
        senkou_b_period: int,
        fast_sma_period: int,
        slow_sma_period: int,
    ) -> None:
        history_size = max(
            tenkan_period,
            kijun_period,
            senkou_b_period,
            fast_sma_period,
            slow_sma_period,
        )
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._tenkan_period = tenkan_period
        self._kijun_period = kijun_period
        self._senkou_b_period = senkou_b_period
        self._fast_sma_period = fast_sma_period
        self._slow_sma_period = slow_sma_period
        self._previous_close: float | None = None
        self._previous_cloud_top: float | None = None
        self._previous_fast_sma: float | None = None
        self._previous_slow_sma: float | None = None

    @staticmethod
    def _midpoint(
        highs: deque[float], lows: deque[float], period: int
    ) -> float | None:
        if len(highs) < period:
            return None
        return (max(list(highs)[-period:]) + min(list(lows)[-period:])) / 2.0

    @staticmethod
    def _sma(values: deque[float], period: int) -> float | None:
        if len(values) < period:
            return None
        return sum(list(values)[-period:]) / period

    def update(self, high: float, low: float, close: float) -> str | None:
        """Append one bar and return LONG, SHORT, or None."""
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        tenkan = self._midpoint(self._highs, self._lows, self._tenkan_period)
        kijun = self._midpoint(self._highs, self._lows, self._kijun_period)
        senkou_b = self._midpoint(
            self._highs, self._lows, self._senkou_b_period
        )
        cloud_top = (
            max((tenkan + kijun) / 2.0, senkou_b)
            if tenkan is not None and kijun is not None and senkou_b is not None
            else None
        )
        fast_sma = self._sma(self._closes, self._fast_sma_period)
        slow_sma = self._sma(self._closes, self._slow_sma_period)
        signal = crossover_signal(
            close=close,
            cloud_top=cloud_top,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            previous_close=self._previous_close,
            previous_cloud_top=self._previous_cloud_top,
            previous_fast_sma=self._previous_fast_sma,
            previous_slow_sma=self._previous_slow_sma,
        )
        self._previous_close = close
        self._previous_cloud_top = cloud_top
        self._previous_fast_sma = fast_sma
        self._previous_slow_sma = slow_sma
        return signal


STRATEGY_SLUG = "dynamic-kumo-breakout"


def _stop_hit(side: int, avg_entry_price: float | None, high: float, low: float,
              stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed."""
    if side == 0:
        return False
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicKumoBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    fast_sma_period: PositiveInt = 14
    slow_sma_period: PositiveInt = 28
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class DynamicKumoBreakout(Strategy):
    """Reverse between Kumo long entries and SMA short entries.

    The source calculates a lower-cloud exit condition but never submits an
    exit from it. This migration preserves entry-driven reversals and adds no
    take-profit or lower-cloud exit.

    Managed runtime: the legacy fixed 1 ETH order is replaced by one position
    sized by ``capital_fraction_decision`` against the Runtime exposure
    snapshot. Reversals close reduce-only first and open the new side only once
    flat with no pending orders. An added ``stop_loss_pct`` stop from the
    actual average fill latches a reduce-only exit until flat with no orders.
    """

    def __init__(self, config: DynamicKumoBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self.instrument: Instrument | None = None
        self._signals = self._new_signal_state()

    def _new_signal_state(self) -> _SignalState:
        return _SignalState(
            tenkan_period=self.config.tenkan_period,
            kijun_period=self.config.kijun_period,
            senkou_b_period=self.config.senkou_b_period,
            fast_sma_period=self.config.fast_sma_period,
            slow_sma_period=self.config.slow_sma_period,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._update_signal(bar)
        close = bar.close.as_double()
        self._last_close = close
        current_side = self._current_side()
        if self._exit_pending or self._stop_required(bar, current_side):
            self._latch_risk_exit(current_side)
            return
        if self._has_pending():
            return
        if signal == "LONG":
            self._reverse_or_enter(1, current_side, close)
        elif signal == "SHORT":
            self._reverse_or_enter(-1, current_side, close)
        elif current_side == 0 and self._pending_reversal != 0:
            # The reversal close filled while another order was still pending.
            target = self._pending_reversal
            self._pending_reversal = 0
            self._open(target, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _latch_risk_exit(self, current_side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar, current_side: int) -> bool:
        if current_side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(current_side, avg, bar.high.as_double(), bar.low.as_double(),
                         float(self.config.stop_loss_pct))

    def _reverse_or_enter(self, target: int, current_side: int, price: float) -> None:
        """Close the opposite side reduce-only first; open only once actually flat."""
        if current_side == target:
            return
        if current_side != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_reversal = target
            self._last_close = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._open(target, self._last_close)

    def _update_signal(self, bar: Bar) -> str | None:
        """Update rolling values from a bar and return the entry signal."""
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _open(self, target: int, price: float) -> None:
        """Submit one managed opening market order from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if target > 0 else OrderSide.SELL
        self.submit_order(self.order_factory.market(self.config.instrument_id, side, quantity))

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
        self._signals = self._new_signal_state()

"""FMZ SMA crossover strategy with Ichimoku and volume confirmation."""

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


def entry_signal(
    *,
    previous_short_sma: float,
    previous_long_sma: float,
    short_sma: float,
    long_sma: float,
    close: float,
    displaced_senkou_a: float,
    displaced_senkou_b: float,
    volume: float,
    volume_sma: float,
) -> str | None:
    """Return the source entry direction after all bar-close filters pass."""
    volume_confirmed = volume > volume_sma
    crossed_above = previous_short_sma <= previous_long_sma and short_sma > long_sma
    crossed_below = previous_short_sma >= previous_long_sma and short_sma < long_sma
    if (
        crossed_above
        and close > displaced_senkou_a
        and close > displaced_senkou_b
        and volume_confirmed
    ):
        return "LONG"
    if (
        crossed_below
        and close < displaced_senkou_a
        and close < displaced_senkou_b
        and volume_confirmed
    ):
        return "SHORT"
    return None


class _RollingMean:
    """Return a simple moving average after a complete window is available."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            return None
        return sum(self._values) / self._period


class _DonchianMidpoint:
    """Return the midpoint of the highest high and lowest low in a window."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class _DisplacedValue:
    """Expose a value only after the configured Pine history displacement."""

    def __init__(self, displacement: int) -> None:
        self._values: deque[float] = deque(maxlen=displacement + 1)

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return self._values[0]


STRATEGY_SLUG = "sma-ichimoku-volume"


class SmaIchimokuVolumeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ inputs and sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_period: PositiveInt = 14
    long_sma_period: PositiveInt = 21
    volume_sma_period: PositiveInt = 20
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2232


class SmaIchimokuVolumeStrategy(Strategy):
    """Reverse on filtered SMA crosses using completed hourly bars.

    Pine history indexing is preserved by comparing the close with Senkou A and
    Senkou B values calculated exactly ``displacement`` completed bars earlier.
    The source defines no stop-loss or take-profit order and uses Pine's default
    fixed quantity of one; V3 maps that to a managed capital fraction and adds a
    percent stop from the actual average entry.
    """

    def __init__(self, config: SmaIchimokuVolumeStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._reset_indicators()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signal == "LONG" and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == "SHORT" and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)

    def _update_signal(self, bar: Bar) -> str | None:
        """Update every source series and evaluate the current completed bar."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        short_sma = self._short_sma.update(close)
        long_sma = self._long_sma.update(close)
        volume_sma = self._volume_sma.update(volume)
        tenkan = self._tenkan.update(high, low)
        kijun = self._kijun.update(high, low)
        senkou_b = self._senkou_b.update(high, low)
        senkou_a = None if tenkan is None or kijun is None else (tenkan + kijun) / 2.0
        displaced_senkou_a = self._displaced_senkou_a.update(senkou_a)
        displaced_senkou_b = self._displaced_senkou_b.update(senkou_b)

        ready = None not in (
            short_sma,
            long_sma,
            volume_sma,
            displaced_senkou_a,
            displaced_senkou_b,
        )
        signal = None
        if ready and self._previous_short_sma is not None and self._previous_long_sma is not None:
            assert short_sma is not None and long_sma is not None and volume_sma is not None
            assert displaced_senkou_a is not None and displaced_senkou_b is not None
            signal = entry_signal(
                previous_short_sma=self._previous_short_sma,
                previous_long_sma=self._previous_long_sma,
                short_sma=short_sma,
                long_sma=long_sma,
                close=close,
                displaced_senkou_a=displaced_senkou_a,
                displaced_senkou_b=displaced_senkou_b,
                volume=volume,
                volume_sma=volume_sma,
            )
        if short_sma is not None and long_sma is not None:
            self._previous_short_sma = short_sma
            self._previous_long_sma = long_sma
        return signal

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

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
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

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

    def _reset_indicators(self) -> None:
        """Recreate rolling state from the configured source periods."""
        self._short_sma = _RollingMean(self.config.short_sma_period)
        self._long_sma = _RollingMean(self.config.long_sma_period)
        self._volume_sma = _RollingMean(self.config.volume_sma_period)
        self._tenkan = _DonchianMidpoint(self.config.tenkan_period)
        self._kijun = _DonchianMidpoint(self.config.kijun_period)
        self._senkou_b = _DonchianMidpoint(self.config.senkou_b_period)
        self._displaced_senkou_a = _DisplacedValue(self.config.displacement)
        self._displaced_senkou_b = _DisplacedValue(self.config.displacement)
        self._previous_short_sma: float | None = None
        self._previous_long_sma: float | None = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._reset_indicators()
        self._exit_pending = False
        self._deferred_entry = None

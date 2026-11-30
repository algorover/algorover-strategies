from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _VolumeWeightedMovingAverage:
    """Rolling volume-weighted moving average matching Pine ``vwma``."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._samples: deque[tuple[float, float]] = deque(maxlen=length)
        self._weighted_sum = 0.0
        self._volume_sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._samples) == self.length

    @property
    def value(self) -> float:
        if self._volume_sum == 0.0:
            return float("nan")
        return self._weighted_sum / self._volume_sum

    def update(self, close: float, volume: float) -> None:
        if len(self._samples) == self.length:
            old_close, old_volume = self._samples[0]
            self._weighted_sum -= old_close * old_volume
            self._volume_sum -= old_volume
        self._samples.append((close, volume))
        self._weighted_sum += close * volume
        self._volume_sum += volume

    def reset(self) -> None:
        self._samples.clear()
        self._weighted_sum = 0.0
        self._volume_sum = 0.0


def _signal_from_values(
    *,
    fast_vwma: float,
    slow_vwma: float,
    rsi: float,
    oversold: float,
    overbought: float,
) -> tuple[bool, bool]:
    """Return the Pine long and short conditions in their original direction."""

    return (
        fast_vwma > slow_vwma and rsi <= oversold,
        fast_vwma < slow_vwma and rsi >= overbought,
    )


STRATEGY_SLUG = "dual-vwma-rsi-reversal"


class DualVwmaRsiReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_vwma_length: PositiveInt = 30
    slow_vwma_length: PositiveInt = 200
    rsi_length: PositiveInt = 30
    oversold: PositiveFloat = 53.0
    overbought: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class DualVwmaRsiReversal(Strategy):
    """Dual-VWMA trend filter with Wilder-RSI reversal entries.

    FMZ strategy 429562 uses hourly close and volume bars. A long signal requires
    the 30-bar VWMA above the 200-bar VWMA and RSI at or below 53. A short signal
    requires the inverse VWMA ordering and RSI at or above 60. Pine's default
    strategy entry behavior keeps the current side and reverses on an opposite
    signal. The source does not submit stop-loss or take-profit orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replaces fixed
    trade_size), close-then-open flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualVwmaRsiReversalConfig) -> None:
        super().__init__(config)
        if config.fast_vwma_length >= config.slow_vwma_length:
            raise ValueError("fast_vwma_length must be less than slow_vwma_length")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_vwma = _VolumeWeightedMovingAverage(int(config.fast_vwma_length))
        self._slow_vwma = _VolumeWeightedMovingAverage(int(config.slow_vwma_length))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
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
        signals = self._advance(bar)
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
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        if long_signal == short_signal:
            return
        side = OrderSide.BUY if long_signal else OrderSide.SELL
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

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._fast_vwma.update(close, volume)
        self._slow_vwma.update(close, volume)
        self._rsi.update_raw(close)
        if not (
            self._fast_vwma.initialized
            and self._slow_vwma.initialized
            and self._rsi.initialized
        ):
            return None
        return _signal_from_values(
            fast_vwma=self._fast_vwma.value,
            slow_vwma=self._slow_vwma.value,
            rsi=float(self._rsi.value),
            oversold=float(self.config.oversold),
            overbought=float(self.config.overbought),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_all()
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_vwma.reset()
        self._slow_vwma.reset()
        self._rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None

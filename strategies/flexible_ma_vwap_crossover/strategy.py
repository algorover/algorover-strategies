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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "flexible-ma-vwap-crossover"


class FlexibleMaVwapCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    vwap_length: PositiveInt = 14
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class _RollingMean:
    """Maintain a fixed-window arithmetic mean."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._period

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("Moving average is not initialized")
        return self._sum / self._period

    def update(self, value: float) -> None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self._period:
            self._sum -= self._values.popleft()

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _RollingCloseVwap:
    """Maintain the source's close-price rolling VWAP."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._price_volume: deque[float] = deque()
        self._volume: deque[float] = deque()
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._volume) == self._period and self._volume_sum > 0.0

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("VWAP is not initialized")
        return self._price_volume_sum / self._volume_sum

    def update(self, close: float, volume: float) -> None:
        self._price_volume.append(close * volume)
        self._volume.append(volume)
        self._price_volume_sum += close * volume
        self._volume_sum += volume
        if len(self._volume) > self._period:
            self._price_volume_sum -= self._price_volume.popleft()
            self._volume_sum -= self._volume.popleft()

    def reset(self) -> None:
        self._price_volume.clear()
        self._volume.clear()
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0


def _dual_cross_signal(
    previous_fast: float | None,
    previous_slow: float | None,
    previous_vwap: float | None,
    fast: float,
    slow: float,
    vwap: float,
) -> int:
    """Return the source's simultaneous dual crossover direction."""

    if previous_fast is None or previous_slow is None or previous_vwap is None:
        return 0
    if previous_fast <= previous_slow and previous_fast <= previous_vwap:
        if fast > slow and fast > vwap:
            return 1
    if previous_fast >= previous_slow and previous_fast >= previous_vwap:
        if fast < slow and fast < vwap:
            return -1
    return 0


class FlexibleMaVwapCrossover(Strategy):
    """Enter long on a dual upward cross and arm fixed exits on a down cross.

    The source calculates stop and target prices on each buy signal but only
    submits its exit instruction after a simultaneous downward cross. The armed
    levels are evaluated from the following bar to preserve bar-close ordering.

    Managed runtime contract: one long-only position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. The
    added ``stop_loss_pct`` loss exit (always active, unlike the delayed source
    stop) is measured from the actual average fill on completed bars; a hit
    cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FlexibleMaVwapCrossoverConfig) -> None:
        super().__init__(config)
        if not 0.01 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.01 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = _RollingMean(int(config.fast_length))
        self._slow_ma = _RollingMean(int(config.slow_length))
        self._vwap = _RollingCloseVwap(int(config.vwap_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_vwap: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_armed = False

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
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A re-entry that could not open before the next bar is stale.
        self._pending_reversal = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            high, low, is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._exit_armed = False
            self._advance(bar, emit_signal=False)
            self._run_exit_latch(is_long, is_short)
            return

        if is_long and self._exit_armed and self._exit_hit(high=high, low=low):
            self._exit_armed = False
            signal = self._advance(bar, emit_signal=True)
            if signal > 0:
                # Close reduce-only first; the same-bar buy signal opens only once flat.
                self._set_exit_levels(close)
                self._pending_reversal = (OrderSide.BUY, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return

        signal = self._advance(bar, emit_signal=True)
        if signal > 0:
            self._set_exit_levels(close)
            if not is_long and not is_short and not self._has_pending():
                self._enter(OrderSide.BUY, close)
        elif signal < 0 and (is_long or self._has_pending()):
            self._exit_armed = self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _advance(self, bar: Bar, *, emit_signal: bool) -> int:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._fast_ma.update(close)
        self._slow_ma.update(close)
        self._vwap.update(close, volume)
        if not (self._fast_ma.initialized and self._slow_ma.initialized and self._vwap.initialized):
            return 0

        fast = self._fast_ma.value
        slow = self._slow_ma.value
        vwap = self._vwap.value
        signal = (
            _dual_cross_signal(
                self._previous_fast,
                self._previous_slow,
                self._previous_vwap,
                fast,
                slow,
                vwap,
            )
            if emit_signal
            else 0
        )
        self._previous_fast = fast
        self._previous_slow = slow
        self._previous_vwap = vwap
        return signal

    def _set_exit_levels(self, close: float) -> None:
        self._stop_price = close * (1.0 - float(self.config.stop_loss_percent) / 100.0)
        self._take_profit_price = close * (1.0 + float(self.config.take_profit_percent) / 100.0)
        self._exit_armed = False

    def _exit_hit(self, *, high: float, low: float) -> bool:
        return low <= self._stop_price or high >= self._take_profit_price

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._vwap.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._previous_vwap = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_armed = False
        self._pending_reversal = None
        self._exit_pending = False

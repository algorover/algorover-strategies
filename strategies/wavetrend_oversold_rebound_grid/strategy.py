from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "wavetrend-oversold-rebound-grid"


class PineEma:
    """Track Pine's recursive EMA, seeded by the first finite input."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if not math.isfinite(value):
            return self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class WaveTrendSignal:
    """Convert completed HLC3 values into the FMZ WaveTrend action."""

    def __init__(self, *, channel_length: int, average_length: int) -> None:
        self.esa = PineEma(channel_length)
        self.deviation = PineEma(channel_length)
        self.tci = PineEma(average_length)
        self.wt1_values: deque[float] = deque(maxlen=4)

    def update(self, source: float) -> tuple[float, float] | None:
        """Return ``(wt1, wt2)`` once the four-value smoothing window is full."""
        esa = self.esa.update(source)
        assert esa is not None
        deviation = self.deviation.update(abs(source - esa))
        if deviation is None or deviation == 0.0:
            return None
        channel_index = (source - esa) / (0.015 * deviation)
        wt1 = self.tci.update(channel_index)
        if wt1 is None:
            return None
        self.wt1_values.append(wt1)
        if len(self.wt1_values) < 4:
            return None
        wt2 = sum(self.wt1_values) / 4.0
        return wt1, wt2


def wavetrend_action(
    wt1: float,
    wt2: float,
    *,
    overbought_level_1: float,
    oversold_level_1: float,
    oversold_level_3: float,
    oversold_level_5: float,
    oversold_level_6: float,
    oversold_level_7: float,
    oversold_level_8: float,
) -> str | None:
    """Return LONG or REDUCE for the source's mutually exclusive conditions."""
    rising = wt1 > wt2
    long_1 = (
        wt1 < oversold_level_1
        and wt2 < oversold_level_1
        and wt1 > oversold_level_3
        and wt2 > oversold_level_3
        and rising
    )
    long_5 = (
        wt1 < oversold_level_5
        and wt2 < oversold_level_5
        and wt1 > oversold_level_6
        and wt2 > oversold_level_6
        and rising
    )
    long_7 = (
        wt1 < oversold_level_7
        and wt2 < oversold_level_7
        and wt1 > oversold_level_8
        and wt2 > oversold_level_8
        and rising
    )
    long_8 = wt1 < oversold_level_8 and wt2 < oversold_level_8 and rising
    reduce_long = wt1 > overbought_level_1 and wt2 > overbought_level_1 and wt1 < wt2
    if long_1 or long_5 or long_7 or long_8:
        return "LONG"
    if reduce_long:
        return "REDUCE"
    return None


class WaveTrendOversoldReboundGridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 449445 WaveTrend execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    channel_length: PositiveInt = 40
    average_length: PositiveInt = 60
    overbought_level_1: float = 40.0
    overbought_level_2: float = 50.0
    overbought_level_3: float = 70.0
    overbought_level_4: float = 80.0
    overbought_level_5: float = 100.0
    oversold_level_1: float = -40.0
    oversold_level_2: float = -45.0
    oversold_level_3: float = -50.0
    oversold_level_4: float = -55.0
    oversold_level_5: float = -65.0
    oversold_level_6: float = -75.0
    oversold_level_7: float = -85.0
    oversold_level_8: float = -100.0
    reduce_percent: PositiveFloat = 70.0
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000733596


class WaveTrendOversoldReboundGrid(Strategy):
    """Enter one long position in FMZ oversold bands and repeatedly reduce it by 70%.

    V3: the source fixed quantity is replaced by ``initial_capital x leverage x
    order_fraction`` under the Runtime current-equity exposure cap (one position,
    no adds). An added ``stop_loss_pct`` from the actual average fill closes
    reduce-only through a persistent exit latch.
    """

    def __init__(self, config: WaveTrendOversoldReboundGridConfig) -> None:
        super().__init__(config)
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.reduce_percent > 100.0:
            raise ValueError("reduce_percent cannot exceed 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()

    def _new_signal(self) -> WaveTrendSignal:
        return WaveTrendSignal(
            channel_length=self.config.channel_length,
            average_length=self.config.average_length,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = self.signal.update((high + low + close) / 3.0)
        if not allow_orders:
            return
        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        stop_hit = in_position and self._stop_hit(low)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if values is None or self._has_pending_orders():
            return
        wt1, wt2 = values
        action = wavetrend_action(
            wt1,
            wt2,
            overbought_level_1=self.config.overbought_level_1,
            oversold_level_1=self.config.oversold_level_1,
            oversold_level_3=self.config.oversold_level_3,
            oversold_level_5=self.config.oversold_level_5,
            oversold_level_6=self.config.oversold_level_6,
            oversold_level_7=self.config.oversold_level_7,
            oversold_level_8=self.config.oversold_level_8,
        )
        if action == "LONG":
            self._enter_long(close)
        elif action == "REDUCE":
            self._reduce_long()

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        """Mirror Pine's default pyramiding of zero by ignoring entries while long."""
        assert self.instrument is not None
        if self.portfolio.is_net_long(self.config.instrument_id):
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _reduce_long(self) -> None:
        """Submit a reduce-only sell for 70% of each current open long position."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            if not position.is_long:
                continue
            raw_quantity = position.quantity.as_double() * self.config.reduce_percent / 100.0
            try:
                quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            except ValueError:
                continue
            if quantity.as_double() <= 0.0:
                continue
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            )
            self.submit_order(order, position_id=position.id)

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

    def _stop_hit(self, low: float) -> bool:
        """Long percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # Net position without a long strategy record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

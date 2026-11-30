from __future__ import annotations

from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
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


SignalSide = Literal[-1, 0, 1]

STRATEGY_SLUG = "rsi-martingale-strategy"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class WilderRsi:
    """Calculate Pine RSI using Wilder running averages."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self.previous_value: float | None = None
        self._previous_close: float | None = None
        self._up_seed: list[float] = []
        self._down_seed: list[float] = []
        self._average_up: float | None = None
        self._average_down: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        """Advance the indicator by one close and retain the prior RSI value."""
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        up = max(change, 0.0)
        down = max(-change, 0.0)
        if self._average_up is None or self._average_down is None:
            self._up_seed.append(up)
            self._down_seed.append(down)
            if len(self._up_seed) < self.period:
                return
            self._average_up = sum(self._up_seed) / self.period
            self._average_down = sum(self._down_seed) / self.period
        else:
            self._average_up = ((self.period - 1) * self._average_up + up) / self.period
            self._average_down = ((self.period - 1) * self._average_down + down) / self.period

        self.previous_value = self.value
        if self._average_down == 0.0:
            self.value = 100.0
        elif self._average_up == 0.0:
            self.value = 0.0
        else:
            ratio = self._average_up / self._average_down
            self.value = 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        self.value = None
        self.previous_value = None
        self._previous_close = None
        self._up_seed.clear()
        self._down_seed.clear()
        self._average_up = None
        self._average_down = None


def source_entry_signal(
    *,
    previous_rsi: float,
    rsi: float,
    oversold_level: float,
    overbought_level: float,
) -> SignalSide:
    """Return the Pine crossover entry side for the current completed bar."""
    if previous_rsi <= oversold_level and rsi > oversold_level:
        return 1
    if previous_rsi >= overbought_level and rsi < overbought_level:
        return -1
    return 0


def source_martingale_quantity(
    *,
    position_side: SignalSide,
    last_quantity: float | None,
    martingale_multiplier: float,
) -> float | None:
    """Return the effective add quantity under Pine's default pyramiding setting.

    The source does not enable pyramiding, so its same-direction strategy.entry
    calls are rejected while a position is already open.
    """
    if position_side != 0 and last_quantity is not None and martingale_multiplier > 0.0:
        return None
    return None


class RsiMartingaleStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric inputs from FMZ 451493."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    overbought_level: float = 70.0
    oversold_level: float = 30.0
    martingale_multiplier: PositiveFloat = 2.0
    take_profit_percent: float = 0.0
    stop_loss_percent: float = 0.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class RsiMartingaleStrategy(Strategy):
    """Trade hourly RSI threshold crossings while preserving Pine position reversal.

    The source never pyramids (Pine default), so the martingale multiplier never
    enlarges an order; it stays an inactive source input.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 1-unit quantity is a
    managed ``order_fraction`` of ``initial_capital x leverage`` sized through the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite signal
    first closes the open position reduce-only and opens the new side only from
    ``on_position_closed`` once flat with nothing pending. Added ``stop_loss_pct`` loss
    exit from the actual average fill on completed bars (the source zero-percent exits
    stay disabled); it (or a position without an average entry, e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiMartingaleStrategyConfig) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")
        if config.take_profit_percent != 0.0 or config.stop_loss_percent != 0.0:
            raise ValueError("source take-profit and stop-loss percentages must remain zero")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = WilderRsi(config.rsi_length)
        self._last_quantity: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[SignalSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.rsi.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self.rsi.update(bar.close.as_double())
        if bar.ts_event < self.config.trade_start_ns:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            if self._latch_exit(side != 0):
                return
            side = 0
        if self.rsi.value is None or self.rsi.previous_value is None:
            return
        if self._has_inflight_orders():
            return
        target = source_entry_signal(
            previous_rsi=self.rsi.previous_value,
            rsi=self.rsi.value,
            oversold_level=self.config.oversold_level,
            overbought_level=self.config.overbought_level,
        )
        if target != 0 and target != side:
            self._submit_reversing_entry(target, side, bar.close.as_double())
            return
        # Pine's default pyramiding=0 rejects the attempted same-direction add.
        source_martingale_quantity(
            position_side=side,
            last_quantity=self._last_quantity,
            martingale_multiplier=float(self.config.martingale_multiplier),
        )

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self._has_inflight_orders()
        )

    def _submit_reversing_entry(self, target: SignalSide, side: SignalSide, price: float) -> None:
        """Enter from flat, or close the opposite position first and enter once flat."""
        if side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._enter(target, price)

    def _enter(self, target: SignalSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._last_quantity = float(quantity)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._last_quantity = None
        self._exit_pending = False
        self._deferred_entry = None

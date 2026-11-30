from __future__ import annotations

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "inside-bar-momentum-stop-long"


class InsideBarMomentumStopLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class InsideBarMomentumStopLong(Strategy):
    """Long-only bullish inside bar breakout with stop at prior bar low.

    FMZ index 3049 (基于内部涨幅止损的多空动量突破策略Momentum-Breakout-Strategy-Based-on-Internal-Amplitude-Stop-Loss.md).
    Pine: bull_inside_bar = close>open and high<high[1] and low>low[1]; entry at high, stop at
    low[1]-mintick; cancel/stop when low breaches stop. Published Pine is a test harness with
    hardcoded prices — logic follows the variable definitions. Long-only (pattern F+C). Source
    backtest period 3m → 3-MINUTE-LAST-EXTERNAL (catalog reused). Stop-entry at high approximated
    by market when close>=high on signal bar. Managed ``order_fraction`` replaces USD risk sizing.

    Changelog: 2026-08-13 — clear pending entry when price breaches the inside-bar stop before fill
    (Pine ``strategy.cancel`` when ``low < stop``).

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot (long only, one
    position). The source prior-bar-low stop is kept as the loss exit; a hit
    cancels orders and latches reduce-only closes until actually flat with
    nothing pending, with no entry on that path. The stop anchors to the signal
    bar, so an open long without stop state after a restart is closed through the
    same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart protection.
    """

    def __init__(self, config: InsideBarMomentumStopLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._stop_price = 0.0
        self._entry_trigger = 0.0
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar, trade=True)

        low = bar.low.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)

        # No stop state while holding (restart) or a short in this long-only strategy
        # closes rather than holding unprotected.
        exit_hit = in_position and (
            not is_long or self._stop_price <= 0.0 or low <= self._stop_price
        )
        if self._exit_pending or exit_hit:
            self._stop_price = self._entry_trigger = 0.0
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return

        if (
            not is_long
            and self._entry_trigger > 0.0
            and self._stop_price > 0.0
            and low < self._stop_price
        ):
            self._stop_price = self._entry_trigger = 0.0

        if signal and not is_long:
            if close >= self._entry_trigger or high >= self._entry_trigger:
                self._enter(OrderSide.BUY, close)
        elif (
            not is_long
            and self._entry_trigger > 0.0
            and (high >= self._entry_trigger or close >= self._entry_trigger)
        ):
            self._enter(OrderSide.BUY, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()

        signal = False
        if self._prev_high is not None and self._prev_low is not None:
            bull_inside = close > open_ and high < self._prev_high and low > self._prev_low
            if bull_inside:
                tick = float(self.instrument.price_increment) if self.instrument else 0.0
                self._stop_price = self._prev_low - tick
                self._entry_trigger = high
                signal = trade

        self._prev_high = high
        self._prev_low = low
        return signal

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_high = None
        self._prev_low = None
        self._stop_price = 0.0
        self._entry_trigger = 0.0
        self._exit_pending = False

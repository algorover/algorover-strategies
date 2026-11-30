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


STRATEGY_SLUG = "noro-turtle-stop-channel-flip"


class NoroTurtleStopChannelFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enter_fast: PositiveInt = 20
    exit_fast: PositiveInt = 10
    enter_slow: PositiveInt = 55
    exit_slow: PositiveInt = 20
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 70
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NoroTurtleStopChannelFlip(Strategy):
    """Noro dual-system turtle with buy-stop entries and channel stop exits.

    FMZ index 4857 (海龟突破回撤自适应交易策略Turtle-Breakout-Drawdown-Adaptive-Trading-Strategy.md).
    Executable Pine: ``strategy.entry(..., stop=channel)`` when flat and
    ``strategy.exit(..., stop=exit_channel)`` while holding. Drawdown label is
    display-only; no adaptive sizing in code. Default ``needshort=false`` preserved.
    No source chart period → 1-hour bars. Fast buy/sell-stop entries take priority
    over slow when both trigger on the same bar.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). Entries happen only when flat with nothing pending. The
    source channel stop is the loss exit: it cancels open orders and latches reduce-only
    closes until actually flat with nothing pending. After a restart the active system
    is unknown, so the slow exit channel protects the position (bar-derived, no fill
    state needed).
    """

    def __init__(self, config: NoroTurtleStopChannelFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        max_len = max(
            config.enter_fast,
            config.exit_fast,
            config.enter_slow,
            config.exit_slow,
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._active_system = ""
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
        levels = self._advance(bar, trade=False)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if levels is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long:
            exit_stop = (
                levels["fast_lc"]
                if self._active_system == "fast"
                else levels["slow_lc"]
            )
            if low <= exit_stop:
                self._active_system = ""
                self._latch_exit(True)
                return
        elif is_short:
            exit_stop = (
                levels["fast_sc"]
                if self._active_system == "fast"
                else levels["slow_sc"]
            )
            if high >= exit_stop:
                self._active_system = ""
                self._latch_exit(True)
                return

        if self._has_pending() or is_long or is_short:
            return

        if self.config.allow_long:
            if high >= levels["fast_l"]:
                self._enter(OrderSide.BUY, levels["fast_l"], "fast")
            elif high >= levels["slow_l"]:
                self._enter(OrderSide.BUY, levels["slow_l"], "slow")

        if (
            self.config.allow_short
            and not self.portfolio.is_net_long(self.config.instrument_id)
            and not self._has_pending()
        ):
            if low <= levels["fast_s"]:
                self._enter(OrderSide.SELL, levels["fast_s"], "fast")
            elif low <= levels["slow_s"]:
                self._enter(OrderSide.SELL, levels["slow_s"], "slow")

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)

        ef = int(self.config.enter_fast)
        xf = int(self.config.exit_fast)
        es = int(self.config.enter_slow)
        xs = int(self.config.exit_slow)
        need = max(es, ef, xf, xs)
        if len(self._highs) < need or len(self._lows) < need:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        return {
            "fast_l": max(highs[-ef:]),
            "fast_lc": min(lows[-xf:]),
            "fast_s": min(lows[-ef:]),
            "fast_sc": max(highs[-xf:]),
            "slow_l": max(highs[-es:]),
            "slow_lc": min(lows[-xs:]),
            "slow_s": min(lows[-es:]),
            "slow_sc": max(highs[-xs:]),
        }

    def _enter(self, side: OrderSide, stop_price: float, system: str) -> None:
        """Size at the breakout level (source stop price); market order as ported."""
        quantity = self._qty(stop_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._active_system = system

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._active_system = ""
        self._exit_pending = False

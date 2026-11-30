from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "turtle-soup-atr-pyramid-flip"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


@dataclass
class _Leg:
    entry_price: float
    stop_price: float
    take_profit_price: float
    quantity: float


class TurtleSoupAtrPyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    channel_enter: PositiveInt = 20
    channel_exit: PositiveInt = 10
    stop_atr_multiplier: PositiveFloat = 2.5
    take_profit_atr_multiplier: PositiveFloat = 2.5
    pyramid_atr_multiplier: PositiveFloat = 0.5
    max_pyramid_legs: PositiveInt = 4
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.125
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class TurtleSoupAtrPyramidFlip(Strategy):
    """Counter-trend turtle soup with ATR brackets and pyramiding.

    FMZ index 4854 (海龟汤策略反趋势交易策略.md). Executable JS: fade 20-bar
    breakouts (long at 20-low, short at 20-high), add every 0.5 ATR adverse
    move up to four legs, 2.5 ATR stop/take-profit per leg, and clear all longs
    at 10-high / all shorts at 10-low. FMZ depth ``sell1``/``buy1`` map to bar
    close; per-leg exits use bar low/high. Per-leg stop/take-profit runs before
    channel clear, matching FMZ loop order. No source chart period → 1-hour bars.
    ``order_fraction`` replaces ``account/(max_positions*2)`` sizing.

    Managed runtime (Strategy Refactor V3): each of the at most ``max_pyramid_legs`` legs is
    one ``capital_fraction_decision`` of ``order_fraction`` (legacy ``leg_fraction`` 0.125 of
    the account balance) against the Runtime exposure snapshot, one leg per bar, and a leg
    is recorded only when its order was submitted. Per-leg stop/take-profit exits are
    reduce-only orders for the leg's recorded quantity (never more than the actual
    position); the channel clear closes the actual position reduce-only. A new side opens
    only when flat with no pending orders. A position without recorded legs (restart or
    residual) or without an average price is latch-closed (cancel orders, reduce-only close
    until flat with nothing pending).
    """

    def __init__(self, config: TurtleSoupAtrPyramidFlipConfig) -> None:
        super().__init__(config)
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be >= 0.1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        total = float(config.order_fraction) * int(config.max_pyramid_legs)
        if total > float(config.max_total_exposure_fraction):
            raise ValueError("order_fraction x max_pyramid_legs exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            int(config.channel_enter),
            int(config.channel_exit),
            int(config.atr_period),
        )
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._long_legs: list[_Leg] = []
        self._short_legs: list[_Leg] = []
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
        if self._exit_pending and self._latch_exit():
            return
        if levels is None:
            return
        if self._untracked_position():
            self._latch_exit()
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        atr = levels["atr"]

        if self._long_legs:
            self._process_leg_exits(
                legs=self._long_legs,
                exit_side=OrderSide.SELL,
                stop_hit=lambda leg: low <= leg.stop_price,
                tp_hit=lambda leg: high >= leg.take_profit_price,
            )
            if self._long_legs:
                if close >= levels["highest_exit"]:
                    self._close_legs(self._long_legs)
                elif len(self._long_legs) < int(self.config.max_pyramid_legs):
                    last = self._long_legs[-1]
                    if last.entry_price - close >= float(self.config.pyramid_atr_multiplier) * atr:
                        if not self._has_pending():
                            self._add_leg(
                                self._long_legs,
                                side=OrderSide.BUY,
                                price=close,
                                atr=atr,
                            )

        if self._short_legs:
            self._process_leg_exits(
                legs=self._short_legs,
                exit_side=OrderSide.BUY,
                stop_hit=lambda leg: high >= leg.stop_price,
                tp_hit=lambda leg: low <= leg.take_profit_price,
            )
            if self._short_legs:
                if close <= levels["lowest_exit"]:
                    self._close_legs(self._short_legs)
                elif len(self._short_legs) < int(self.config.max_pyramid_legs):
                    last = self._short_legs[-1]
                    if close - last.entry_price >= float(self.config.pyramid_atr_multiplier) * atr:
                        if not self._has_pending():
                            self._add_leg(
                                self._short_legs,
                                side=OrderSide.SELL,
                                price=close,
                                atr=atr,
                            )

        if self._has_pending() or not self.portfolio.is_flat(self.config.instrument_id):
            return

        if not self._long_legs and close <= levels["lowest_enter"]:
            self._open_side(
                legs=self._long_legs,
                side=OrderSide.BUY,
                price=close,
                atr=atr,
            )
        elif not self._short_legs and close >= levels["highest_enter"]:
            self._open_side(
                legs=self._short_legs,
                side=OrderSide.SELL,
                price=close,
                atr=atr,
            )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)

        if self._prev_close is not None:
            true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.atr_period)
            if self._atr is None:
                self._atr_seed.append(true_range)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, true_range, period)
        self._prev_close = close
        self._highs.append(high)
        self._lows.append(low)

        if self._atr is None:
            return None

        enter = int(self.config.channel_enter)
        exit_len = int(self.config.channel_exit)
        if len(prev_highs) < enter or len(prev_lows) < enter:
            return None
        if len(prev_highs) < exit_len or len(prev_lows) < exit_len:
            return None

        return {
            "atr": self._atr,
            "highest_enter": max(prev_highs[-enter:]),
            "lowest_enter": min(prev_lows[-enter:]),
            "highest_exit": max(prev_highs[-exit_len:]),
            "lowest_exit": min(prev_lows[-exit_len:]),
        }

    def _open_side(
        self,
        *,
        legs: list[_Leg],
        side: OrderSide,
        price: float,
        atr: float,
    ) -> None:
        legs.clear()
        self._add_leg(legs, side=side, price=price, atr=atr)

    def _add_leg(
        self,
        legs: list[_Leg],
        *,
        side: OrderSide,
        price: float,
        atr: float,
    ) -> None:
        stop_mult = float(self.config.stop_atr_multiplier)
        tp_mult = float(self.config.take_profit_atr_multiplier)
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
        if side == OrderSide.BUY:
            leg = _Leg(
                entry_price=price,
                stop_price=price - stop_mult * atr,
                take_profit_price=price + tp_mult * atr,
                quantity=float(quantity),
            )
        else:
            leg = _Leg(
                entry_price=price,
                stop_price=price + stop_mult * atr,
                take_profit_price=price - tp_mult * atr,
                quantity=float(quantity),
            )
        legs.append(leg)

    def _process_leg_exits(
        self,
        *,
        legs: list[_Leg],
        exit_side: OrderSide,
        stop_hit,
        tp_hit,
    ) -> None:
        remaining: list[_Leg] = []
        for leg in legs:
            if stop_hit(leg) or tp_hit(leg):
                self._reduce_leg(leg, exit_side=exit_side)
            else:
                remaining.append(leg)
        legs[:] = remaining

    def _close_legs(self, legs: list[_Leg]) -> None:
        """Channel clear: close the actual position reduce-only."""
        if not legs:
            return
        legs.clear()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _reduce_leg(self, leg: _Leg, *, exit_side: OrderSide) -> None:
        """Reduce one leg by its recorded quantity, never more than the actual position."""
        assert self.instrument is not None
        actual = self._position_quantity()
        quantity = min(leg.quantity, actual)
        if quantity <= 0.0:
            return
        order_quantity = self.instrument.make_qty(quantity)
        if order_quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=order_quantity,
                reduce_only=True,
            ),
        )

    def _position_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(float(position.quantity.as_double()) for position in positions)

    def _untracked_position(self) -> bool:
        """True for a position the leg book does not describe (restart or residual)."""
        if self._has_pending():
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return False
        if (is_long and not self._long_legs) or (is_short and not self._short_legs):
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return not positions or float(positions[0].avg_px_open) <= 0.0

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._long_legs.clear()
        self._short_legs.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._atr = None
        self._atr_seed.clear()
        self._long_legs.clear()
        self._short_legs.clear()
        self._exit_pending = False

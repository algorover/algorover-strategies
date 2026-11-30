from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fvg-momentum-scalping"

@dataclass(frozen=True)
class SignalDecision:
    """Return the source signal and its signal-time take-profit price."""

    side: OrderSide
    take_profit_price: float


def fvg_signal(
    bars: list[tuple[float, float, float]],
    *,
    long_target_multiplier: float,
    short_target_multiplier: float,
) -> SignalDecision | None:
    """Return the Pine signal calculated from four completed OHLC bars.

    Each tuple contains low, high, and close in chronological order.
    """
    if len(bars) < 4:
        return None

    current = bars[-1]
    one_bar_ago = bars[-2]
    three_bars_ago = bars[-4]
    recent = bars[-3:]
    fvg_low = min(bar[0] for bar in recent)
    fvg_high = max(bar[1] for bar in recent)
    fvg_mid = (fvg_low + fvg_high) / 2.0

    bullish_fvg = one_bar_ago[0] > three_bars_ago[1]
    bearish_fvg = one_bar_ago[1] < three_bars_ago[0]
    buy_condition = bullish_fvg and current[2] >= fvg_mid and current[0] <= fvg_high
    sell_condition = bearish_fvg and current[2] <= fvg_mid and current[1] >= fvg_low
    if buy_condition:
        return SignalDecision(OrderSide.BUY, current[1] * long_target_multiplier)
    if sell_condition:
        return SignalDecision(OrderSide.SELL, current[0] * short_target_multiplier)
    return None


def trailing_stop(
    bars: list[tuple[float, float, float]],
    *,
    side: OrderSide,
    entry_price: float,
    long_fvg_multiplier: float,
    long_entry_multiplier: float,
    short_fvg_multiplier: float,
    short_entry_multiplier: float,
) -> float:
    """Return the source three-bar stop adjusted against average entry price."""
    recent = bars[-3:]
    if side == OrderSide.BUY:
        fvg_low = min(bar[0] for bar in recent)
        return max(fvg_low * long_fvg_multiplier, entry_price * long_entry_multiplier)
    fvg_high = max(bar[1] for bar in recent)
    return min(fvg_high * short_fvg_multiplier, entry_price * short_entry_multiplier)


class FvgMomentumScalpingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric constants from FMZ strategy 452736."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_bars: PositiveInt = 3
    long_target_multiplier: PositiveFloat = 1.0012
    short_target_multiplier: PositiveFloat = 0.994
    long_fvg_stop_multiplier: PositiveFloat = 0.997
    long_entry_stop_multiplier: PositiveFloat = 0.995
    short_fvg_stop_multiplier: PositiveFloat = 1.003
    short_entry_stop_multiplier: PositiveFloat = 1.005
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class FvgMomentumScalping(Strategy):
    """Bar-based migration of the bidirectional FVG momentum strategy.

    Opening bracket entries go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (formerly a fixed 1 HYPE quantity). An opposite
    signal cancels the bracket and closes reduce-only first; the new bracket is submitted
    in ``on_position_closed`` only when the account is flat with no pending orders. The
    source's resting stop (bounded by the actual average entry price) is the loss exit.
    If an open position has no live stop order (e.g. after a restart), the stop is rebuilt
    from ``avg_px_open`` as a reduce-only stop-market order, or the position is closed
    through a persistent latch when the completed bar already breached that level or no
    strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, guarded reversal, stop
    rebuild and exit latch.
    """

    def __init__(self, config: FvgMomentumScalpingConfig) -> None:
        super().__init__(config)
        if config.lookback_bars != 3:
            raise ValueError("The source FVG calculation requires a three-bar lookback")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_fvg_stop_multiplier", "long_entry_stop_multiplier"):
            if not 0.5 <= getattr(config, name) <= 0.9999:
                raise ValueError(f"{name} must be within [0.5, 0.9999]")
        for name in ("short_fvg_stop_multiplier", "short_entry_stop_multiplier"):
            if not 1.0001 <= getattr(config, name) <= 1.5:
                raise ValueError(f"{name} must be within [1.0001, 1.5]")

        self.instrument: Instrument | None = None
        self.bars: deque[Bar] = deque(maxlen=4)
        self.stop_order: Order | None = None
        self.target_order: Order | None = None
        self.pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self.bars.append(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._unprotected(bar, long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if len(self.bars) < 4:
            return

        decision = fvg_signal(
            self._price_bars(),
            long_target_multiplier=self.config.long_target_multiplier,
            short_target_multiplier=self.config.short_target_multiplier,
        )

        if is_long or is_short:
            self._update_stop(OrderSide.BUY if is_long else OrderSide.SELL)

        if decision is None:
            return

        same_side = (decision.side == OrderSide.BUY and is_long) or (
            decision.side == OrderSide.SELL and is_short
        )
        if same_side:
            self._update_target(decision.take_profit_price)
            return

        if is_long or is_short:
            # Pine reverses an opposite position before establishing the new side; the
            # new bracket opens only once actually flat with nothing pending.
            self.pending_reversal = (decision.side, decision.take_profit_price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not self._has_orders():
            self._submit_bracket(decision.side, decision.take_profit_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.stop_order = None
        self.target_order = None
        if self.pending_reversal is None:
            return
        side, take_profit_price = self.pending_reversal
        self.pending_reversal = None
        if self._exit_pending or not self._is_flat() or self._has_orders():
            return
        self._submit_bracket(side, take_profit_price)

    def _unprotected(self, bar: Bar, *, long: bool) -> bool:
        """Return True when the open position must be closed rather than held.

        A missing live stop order (e.g. after a restart) is rebuilt from the actual
        average entry price as a reduce-only stop-market order.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self.stop_order is not None and not self.stop_order.is_closed:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        side = OrderSide.BUY if long else OrderSide.SELL
        level = self._current_stop(side, entry)
        if long and bar.low.as_double() <= level:
            return True
        if not long and bar.high.as_double() >= level:
            return True
        try:
            trigger = self.instrument.make_price(level)
        except ValueError:
            return True
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if long else OrderSide.BUY,
            quantity=positions[0].quantity,
            trigger_price=trigger,
            reduce_only=True,
        )
        self.stop_order = order
        self.submit_order(order)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_orders():
            return True
        self._exit_pending = False
        self.stop_order = None
        self.target_order = None
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _price_bars(self) -> list[tuple[float, float, float]]:
        """Return low, high, and close values for pure signal calculations."""
        return [
            (bar.low.as_double(), bar.high.as_double(), bar.close.as_double())
            for bar in self.bars
        ]

    def _position_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return positions[0].avg_px_open

    def _current_stop(self, side: OrderSide, entry_price: float) -> float:
        return trailing_stop(
            self._price_bars(),
            side=side,
            entry_price=entry_price,
            long_fvg_multiplier=self.config.long_fvg_stop_multiplier,
            long_entry_multiplier=self.config.long_entry_stop_multiplier,
            short_fvg_multiplier=self.config.short_fvg_stop_multiplier,
            short_entry_multiplier=self.config.short_entry_stop_multiplier,
        )

    def _update_stop(self, side: OrderSide) -> None:
        entry_price = self._position_entry_price()
        if entry_price is None or self.stop_order is None or not self.stop_order.is_open:
            return
        stop_price = self.instrument.make_price(self._current_stop(side, entry_price))
        if stop_price != self.stop_order.trigger_price:
            self.modify_order(self.stop_order, trigger_price=stop_price)

    def _update_target(self, take_profit_price: float) -> None:
        if self.target_order is None or not self.target_order.is_open:
            return
        price = self.instrument.make_price(take_profit_price)
        if price != self.target_order.price:
            self.modify_order(self.target_order, price=price)

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, side: OrderSide, take_profit_price: float) -> None:
        assert self.instrument is not None
        entry_reference = self.bars[-1].close.as_double()
        try:
            stop = self.instrument.make_price(self._current_stop(side, entry_reference))
            take_profit = self.instrument.make_price(take_profit_price)
        except ValueError:
            self.log.warning("Calculated bracket price is outside instrument limits")
            return
        quantity = self._qty(entry_reference)
        if quantity is None:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=stop,
            tp_price=take_profit,
            tp_post_only=False,
        )
        self.stop_order = order_list.orders[1]
        self.target_order = order_list.orders[2]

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
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self.stop_order = None
        self.target_order = None
        self.pending_reversal = None
        self._exit_pending = False

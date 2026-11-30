from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

from collections import deque
from math import isqrt
from typing import Sequence

STRATEGY_SLUG = "hull-atr-slope-flip-bracket"


def hull_moving_average(values: Sequence[float], length: int) -> float | None:
    if length < 1:
        raise ValueError("length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, isqrt(length))
    required = length + root_length - 1
    if len(values) < required:
        return None

    def weighted_average(window: Sequence[float]) -> float:
        denominator = len(window) * (len(window) + 1) / 2
        return sum((index + 1) * value for index, value in enumerate(window)) / denominator

    transformed: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        long_value = weighted_average(values[end - length : end])
        short_value = weighted_average(values[end - half_length : end])
        transformed.append(2.0 * short_value - long_value)
    return weighted_average(transformed)


class HullAtrSlopeFlipBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HullAtrSlopeFlipBracket(Strategy):
    """HMA(close[1]) slope sticky flip with percent bracket exits.

    FMZ index 5212 (Adaptive-ATR-Moving-Average-Trading-Strategy.md). Pine labels
    the series ATR but ``func_hma`` uses lagged close; long when HMA rises, short
    when it falls. Pine ``strategy.exit`` tick profit/loss 150/50 converted to
    6%/2% entry brackets (1:3). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Bracket exits (stop_loss_pct / take_profit_pct from the entry
    signal close) cancel open orders and close reduce-only through a latch until flat with
    nothing pending. After a restart without bracket state the levels are rebuilt from the
    actual average entry price; a net position without a strategy position record is
    closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart rebuild.
    """

    def __init__(self, config: HullAtrSlopeFlipBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = int(config.hma_length) + isqrt(int(config.hma_length)) + 2
        self._closes: deque[float] = deque(maxlen=history)
        self._prev_hma: float | None = None
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        self._act(side, bar)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.append(close)
        lagged = list(self._closes)[:-1]
        hma = hull_moving_average(lagged, int(self.config.hma_length)) if lagged else None
        long_sig = short_sig = False
        if hma is not None and self._prev_hma is not None and trade:
            long_sig = hma > self._prev_hma
            short_sig = hma < self._prev_hma
        if hma is not None:
            self._prev_hma = hma
        return long_sig, short_sig

    def _set_brackets(self, side: OrderSide, price: float) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            self._long_sl = price * (100.0 - sl) / 100.0
            self._long_tp = price * (100.0 + tp) / 100.0
            self._short_sl = self._short_tp = 0.0
        else:
            self._short_sl = price * (100.0 + sl) / 100.0
            self._short_tp = price * (100.0 - tp) / 100.0
            self._long_sl = self._long_tp = 0.0

    def _clear_brackets(self) -> None:
        self._long_sl = self._long_tp = 0.0
        self._short_sl = self._short_tp = 0.0

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Bracket exit check; rebuilds missing levels from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        if is_long and (self._long_sl <= 0.0 or self._long_tp <= 0.0) or (
            not is_long and (self._short_sl <= 0.0 or self._short_tp <= 0.0)
        ):
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        if is_long:
            return low <= self._long_sl or high >= self._long_tp
        return high >= self._short_sl or low <= self._short_tp

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(side, price)
        return True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    # --- Strategy Refactor V3 order handling ------------------------------------------

    def _act(self, side: OrderSide | None, bar: Bar) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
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
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_hma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

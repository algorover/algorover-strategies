from __future__ import annotations

import math
from collections import deque

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-hma-trend-following"


def _weighted_average(values: list[float], length: int) -> float:
    window = values[-length:]
    denominator = length * (length + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, 1)) / denominator


def _ema(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    alpha = 2.0 / (length + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def _hma(values: list[float], length: int) -> float | None:
    """Return the current Pine-style HMA using truncated half length."""
    half_length = max(1, int(length / 2))
    root_length = max(1, math.floor(math.sqrt(length)))
    required = length + root_length - 1
    if len(values) < required:
        return None
    differences: list[float] = []
    first_end = len(values) - root_length + 1
    for end in range(first_end, len(values) + 1):
        prefix = values[:end]
        differences.append(
            2.0 * _weighted_average(prefix, half_length)
            - _weighted_average(prefix, length),
        )
    return _weighted_average(differences, root_length)


def _source_close(
    open_price: float,
    high: float,
    low: float,
    close: float,
    use_heikin_ashi: bool,
) -> float:
    if use_heikin_ashi:
        return (open_price + high + low + close) / 4.0
    return close


def _trend(values: list[float], ema_length: int, hma_length: int) -> int:
    ema_value = _ema(values, ema_length)
    hma_value = _hma(values, hma_length)
    if ema_value is None or hma_value is None:
        return 0
    if ema_value > hma_value:
        return 1
    if ema_value < hma_value:
        return -1
    return 0


def _exit_reason(
    *,
    trend: int,
    close: float,
    entry_price: float,
    previous_close: float | None,
    previous_stop: float | None,
    stop_price: float,
    use_stop_loss: bool,
) -> str | None:
    """Match the source's profitable bearish exit and close-cross stop."""
    if trend < 0 and close > entry_price:
        return "trend"
    crossed_stop = (
        use_stop_loss
        and previous_close is not None
        and previous_stop is not None
        and stop_price > close
        and previous_stop < previous_close
    )
    return "stop" if crossed_stop else None


class EmaHmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_heikin_ashi: bool = True
    use_stop_loss: bool = True
    ema_length: PositiveInt = 9
    hma_length: PositiveInt = 69
    stop_loss_percent: float = -6.5
    hard_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 77
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.18


class EmaHmaTrendFollowing(Strategy):
    """Long-only EMA/HMA trend strategy migrated from FMZ strategy 431224.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source exits are kept: a bearish alignment closes only a
    profitable position, and the optional ``stop_loss_percent`` stop follows the source
    close-cross rule. Because that cross can be skipped by a gap or a restart, an always-on
    ``hard_stop_loss_pct`` completed-bar loss exit from the actual average entry price is
    added (rebuilt from the cache after a restart); it cancels open orders and latches
    reduce-only closing until flat with nothing pending. A net position without a strategy
    position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, hard_stop_loss_pct from the
    actual fill and exit latch.
    """

    def __init__(self, config: EmaHmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if not -50.0 <= config.stop_loss_percent <= 0.0:
            raise ValueError("stop_loss_percent must be between -50 and 0")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._sources: deque[float] = deque(
            maxlen=int(config.hma_length) + math.floor(math.sqrt(config.hma_length)) + 256,
        )
        self._entry_price = 0.0
        self._previous_close: float | None = None
        self._previous_stop: float | None = None
        self._had_long_previous_bar = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - self._warmup_delta()
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def _warmup_delta(self):
        from datetime import timedelta

        return timedelta(days=int(self.config.warmup_days))

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        close = bar.close.as_double()
        trend = self._update_signal(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._previous_close = close
                self._previous_stop = None
                self._had_long_previous_bar = False
                return
            is_long = is_short = False

        if is_long:
            self._refresh_entry_price()
            stop_price = self._entry_price * (1.0 + self.config.stop_loss_percent / 100.0)
            reason = _exit_reason(
                trend=trend,
                close=close,
                entry_price=self._entry_price,
                previous_close=self._previous_close if self._had_long_previous_bar else None,
                previous_stop=self._previous_stop if self._had_long_previous_bar else None,
                stop_price=stop_price,
                use_stop_loss=self.config.use_stop_loss,
            )
            if reason is not None and not self._has_pending_orders():
                self.close_all_positions(trade_id, reduce_only=True)
            self._previous_stop = stop_price
        else:
            self._entry_price = 0.0
            self._previous_stop = None
            if trend > 0 and not is_short and not self._has_pending_orders():
                self._enter_long(close)

        self._previous_close = close
        self._had_long_previous_bar = is_long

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
        pct = float(self.config.hard_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _update_signal(self, bar: Bar) -> int:
        source = _source_close(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            self.config.use_heikin_ashi,
        )
        self._sources.append(source)
        return _trend(list(self._sources), int(self.config.ema_length), int(self.config.hma_length))

    def _refresh_entry_price(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            self._entry_price = float(positions[0].avg_px_open)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._entry_price = 0.0
        self._previous_close = None
        self._previous_stop = None
        self._had_long_previous_bar = False
        self._exit_pending = False

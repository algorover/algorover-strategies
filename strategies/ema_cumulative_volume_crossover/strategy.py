from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-cumulative-volume-crossover"


@dataclass(frozen=True)
class _SignalSnapshot:
    ema: float | None
    rolling_vwap: float | None
    long_entry: bool
    long_exit: bool
    short_entry: bool
    short_exit: bool
    close_crossed_below_ema: bool


class _SignalState:
    """Maintain Pine-compatible EMA and rolling price-volume state."""

    def __init__(self, ema_length: int, cumulative_period: int) -> None:
        self.ema_length = ema_length
        self.cumulative_period = cumulative_period
        self._ema_seed: deque[float] = deque(maxlen=ema_length)
        self._price_volumes: deque[float] = deque(maxlen=cumulative_period)
        self._volumes: deque[float] = deque(maxlen=cumulative_period)
        self._ema: float | None = None
        self._previous_ema: float | None = None
        self._previous_vwap: float | None = None
        self._previous_close: float | None = None
        self._previous_open: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float, volume: float) -> _SignalSnapshot:
        previous_ema = self._ema
        previous_vwap = self._current_vwap()

        self._update_ema(close)
        typical_price = (high + low + close) / 3.0
        self._price_volumes.append(typical_price * volume)
        self._volumes.append(volume)
        rolling_vwap = self._current_vwap()

        ready = (
            self._ema is not None
            and rolling_vwap is not None
            and previous_ema is not None
            and previous_vwap is not None
        )
        long_entry = bool(ready and previous_ema <= previous_vwap and self._ema > rolling_vwap)
        long_exit = bool(ready and previous_ema >= previous_vwap and self._ema < rolling_vwap)
        ema_crossed_above = bool(ready and previous_ema <= previous_vwap and self._ema > rolling_vwap)
        close_crossed_below_ema = bool(
            self._previous_close is not None
            and previous_ema is not None
            and self._ema is not None
            and self._previous_close >= previous_ema
            and close < self._ema
        )

        short_entry = bool(
            ready
            and self._previous_close is not None
            and self._previous_open is not None
            and close < rolling_vwap
            and close < open_price
            and self._previous_close < rolling_vwap
            and self._previous_close < self._previous_open
            and close < self._previous_close
            and self._ema >= rolling_vwap
        )
        bullish_recovery = bool(
            ready
            and self._ema < rolling_vwap
            and close > rolling_vwap
            and open_price > rolling_vwap
            and close > open_price
        )
        short_exit = bullish_recovery or ema_crossed_above

        self._previous_ema = previous_ema
        self._previous_vwap = previous_vwap
        self._previous_close = close
        self._previous_open = open_price
        return _SignalSnapshot(
            ema=self._ema,
            rolling_vwap=rolling_vwap,
            long_entry=long_entry,
            long_exit=long_exit,
            short_entry=short_entry,
            short_exit=short_exit,
            close_crossed_below_ema=close_crossed_below_ema,
        )

    def _update_ema(self, close: float) -> None:
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == self.ema_length:
                self._ema = sum(self._ema_seed) / self.ema_length
            return
        alpha = 2.0 / (self.ema_length + 1.0)
        self._ema = alpha * close + (1.0 - alpha) * self._ema

    def _current_vwap(self) -> float | None:
        if len(self._volumes) < self.cumulative_period:
            return None
        total_volume = sum(self._volumes)
        if total_volume <= 0.0:
            return None
        return sum(self._price_volumes) / total_volume


class EmaCumulativeVolumeCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    cumulative_period: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 8.0
    take_partial_profits: bool = False
    trade_direction: str = "LONG"
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaCumulativeVolumeCrossover(Strategy):
    """Trade the FMZ EMA and rolling cumulative-volume crossover.

    The source selects either long or short mode. Long mode enters on an EMA
    crossover above rolling VWAP and exits on the opposite crossover or its
    fixed stop. Short mode preserves the source's two-bar bearish entry and
    bullish recovery exit. Optional profit-taking reduces one third of the
    open position before the remaining lifecycle continues.

    Managed runtime contract: one position in the selected direction. The source
    sized ``min(risk_capital_pct / stop_loss_pct, 1)`` of equity (1.0 with the source
    10/8 inputs); the opening order is now ``initial_capital x leverage x order_fraction``
    (1.0 at 1x) from the shared capital-fraction decision against the Runtime exposure
    snapshot. The source close-based ``stop_loss_pct`` from the actual average fill is
    derived from the cached position on every bar, so a restarted position is protected
    without stored state; it cancels open orders and latches reduce-only closes until
    actually flat with nothing pending. Partial reductions use the actual position.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and stop exit latch.
    """

    def __init__(self, config: EmaCumulativeVolumeCrossoverConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        direction = config.trade_direction.upper()
        if direction not in {"LONG", "SHORT"}:
            raise ValueError("trade_direction must be LONG or SHORT")
        self.trade_direction = direction
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signals = _SignalState(config.ema_length, config.cumulative_period)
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
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        snapshot = self._update_signals(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        close = bar.close.as_double()
        # The source close-based stop is checked before readiness/pending gates so a
        # restarted or partially reducing position is never left unprotected.
        if self._exit_pending or (in_position and self._stop_hit(close)):
            if self._latch_exit(in_position):
                return
            in_position = is_long = is_short = False
        if snapshot.ema is None or snapshot.rolling_vwap is None or self._has_pending():
            return

        position = self._open_position()
        if in_position and position is not None:
            entry_price = float(position.avg_px_open)
            stop_ratio = float(self.config.stop_loss_pct) / 100.0
            if is_long:
                partial_hit = close > entry_price * (1.0 + stop_ratio) and snapshot.close_crossed_below_ema
                if snapshot.long_exit:
                    self.close_all_positions(instrument_id, reduce_only=True)
                elif self.config.take_partial_profits and partial_hit:
                    self._reduce_position(position, OrderSide.SELL)
            elif is_short:
                partial_hit = close < entry_price * (1.0 - stop_ratio)
                if snapshot.short_exit:
                    self.close_all_positions(instrument_id, reduce_only=True)
                elif self.config.take_partial_profits and partial_hit:
                    self._reduce_position(position, OrderSide.BUY)
            return
        if in_position or position is not None:
            return

        if self.trade_direction == "LONG" and snapshot.long_entry:
            self._enter(OrderSide.BUY, close)
        elif self.trade_direction == "SHORT" and snapshot.short_entry:
            self._enter(OrderSide.SELL, close)

    def _update_signals(self, bar: Bar) -> _SignalSnapshot:
        return self.signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, close: float) -> bool:
        """Source close-based stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and close * 100.0 < average * (100.0 - pct):
                return True
            if position.is_short and close * 100.0 > average * (100.0 + pct):
                return True
        return False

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

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_position(self) -> Position | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._entry_quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _entry_quantity(self, price: float):
        """Size the opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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

    def _reduce_position(self, position: Position, side: OrderSide) -> None:
        assert self.instrument is not None
        raw = position.quantity.as_double() / 3.0
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            )
        except ValueError:
            return
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signals = _SignalState(self.config.ema_length, self.config.cumulative_period)
        self._exit_pending = False

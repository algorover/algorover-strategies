from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


class _SmaCrossWithSessionVwap:
    """Track Pine-style SMA crosses and UTC-day anchored ``ta.vwap(close)``.

    ``update`` returns ``(cross_up, cross_down, vwap)`` after consuming a bar.
    Crosses remain false until both moving averages have complete windows.
    """

    def __init__(self, short_period: int, long_period: int) -> None:
        self._short_closes: deque[float] = deque(maxlen=short_period)
        self._long_closes: deque[float] = deque(maxlen=long_period)
        self._short_period = short_period
        self._long_period = long_period
        self._previous_difference: float | None = None
        self._session_day: int | None = None
        self._cumulative_price_volume = 0.0
        self._cumulative_volume = 0.0

    def update(
        self,
        close: float,
        volume: float,
        ts_event: int,
    ) -> tuple[bool, bool, float]:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = dt.year * 10000 + dt.month * 100 + dt.day
        if self._session_day != day_key:
            self._session_day = day_key
            self._cumulative_price_volume = 0.0
            self._cumulative_volume = 0.0
        self._cumulative_price_volume += close * volume
        self._cumulative_volume += volume
        vwap = (
            self._cumulative_price_volume / self._cumulative_volume
            if self._cumulative_volume > 0.0
            else close
        )

        self._short_closes.append(close)
        self._long_closes.append(close)
        if len(self._long_closes) < self._long_period:
            return False, False, vwap

        short_sma = sum(self._short_closes) / self._short_period
        long_sma = sum(self._long_closes) / self._long_period
        difference = short_sma - long_sma
        cross_up = self._previous_difference is not None and self._previous_difference <= 0.0 < difference
        cross_down = self._previous_difference is not None and self._previous_difference >= 0.0 > difference
        self._previous_difference = difference
        return cross_up, cross_down, vwap


def _barrier_exit(
    *,
    side: int,
    open_price: float,
    high: float,
    low: float,
    stop_price: float,
    take_profit_price: float,
) -> bool:
    """Return whether Pine's inferred intrabar path reaches either barrier."""

    if side > 0:
        stop_hit = low <= stop_price
        take_profit_hit = high >= take_profit_price
    else:
        stop_hit = high >= stop_price
        take_profit_hit = low <= take_profit_price
    if not (stop_hit and take_profit_hit):
        return stop_hit or take_profit_hit

    # Both paths exit the position; the path rule matters only to fill price,
    # which this strategy delegates to the engine's market close.
    return True


def _entry_signals(
    *,
    cross_up: bool,
    cross_down: bool,
    vwap: float,
    close: float,
) -> tuple[bool, bool]:
    """Return source-order long and short conditions without extra filters."""

    return cross_up and vwap > close, cross_down and vwap < close


STRATEGY_SLUG = "momentum-breakthrough-atr-volatility-strategy"


class MomentumBreakthroughAtrVolatilityStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_period: PositiveInt = 50
    long_sma_period: PositiveInt = 200
    take_profit_ticks: PositiveFloat = 5.0
    stop_loss_ticks: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000734


class MomentumBreakthroughAtrVolatilityStrategy(Strategy):
    """Port FMZ 438480 without changing its counter-VWAP entry direction.

    The source enters long on an SMA(50/200) upward cross only when session
    VWAP is above close, and enters short on the mirrored condition. Any
    opposite SMA cross closes the current position. Pine ``strategy.exit``
    ``profit`` and ``loss`` values are tick distances, despite the source
    variable names referring to percentages.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed 1-unit order is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps 1 HYPE at the benchmark-window median close). A reversal
    closes the opposite position reduce-only first and opens only once flat with nothing
    pending. A tick stop or take-profit exit cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending; no entry on that path.
    After a restart without in-memory barrier levels they are rebuilt from the actual
    average entry price, and a position without a strategy position record is closed.
    """

    def __init__(self, config: MomentumBreakthroughAtrVolatilityStrategyConfig) -> None:
        super().__init__(config)
        if config.short_sma_period >= config.long_sma_period:
            raise ValueError("short_sma_period must be less than long_sma_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_ticks < 1.0:
            raise ValueError("stop_loss_ticks must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SmaCrossWithSessionVwap(
            int(config.short_sma_period),
            int(config.long_sma_period),
        )
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._side = 0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        cross_up, cross_down, vwap, close = self._advance(bar)
        if self._risk_exit(bar) or self._has_pending():
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        long_entry, short_entry = _entry_signals(
            cross_up=cross_up,
            cross_down=cross_down,
            vwap=vwap,
            close=close,
        )
        target: OrderSide | None = None
        if long_entry and not is_long:
            target = OrderSide.BUY
        elif short_entry and not is_short:
            target = OrderSide.SELL
        if is_long or is_short:
            opposite_cross = (is_long and cross_down) or (is_short and cross_up)
            if opposite_cross or target is not None:
                # Close reduce-only first; a new side opens only once flat with nothing pending.
                self._deferred_entry = (target, close) if target is not None else None
                self._close_position()
            return
        if target is not None:
            self._enter(target, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float, float]:
        close = bar.close.as_double()
        cross_up, cross_down, vwap = self._signals.update(
            close,
            bar.volume.as_double(),
            bar.ts_event,
        )
        return cross_up, cross_down, vwap, close

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the source tick barriers through the exit latch; True while exiting."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        hit = in_position and self._barrier_was_hit(bar, is_long=is_long)
        if self._exit_pending or hit:
            return self._latch_exit(in_position)
        return False

    def _barrier_was_hit(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side = 1 if is_long else -1
        if self._side != side or self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart or missing barrier state: rebuild the source levels from the actual fill.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_barriers(side, entry)
        return _barrier_exit(
            side=self._side,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_price=self._stop_price,
            take_profit_price=self._take_profit_price,
        )

    def _set_barriers(self, side: int, reference_price: float) -> None:
        tick_size = self.instrument.price_increment.as_double()
        take_profit_distance = float(self.config.take_profit_ticks) * tick_size
        stop_distance = float(self.config.stop_loss_ticks) * tick_size
        self._entry_price = reference_price
        self._side = side
        if side > 0:
            self._take_profit_price = reference_price + take_profit_distance
            self._stop_price = reference_price - stop_distance
        else:
            self._take_profit_price = reference_price - take_profit_distance
            self._stop_price = reference_price + stop_distance

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_barriers(1 if side == OrderSide.BUY else -1, reference_price)

    def _clear_barriers(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._side = 0

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_barriers()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self._close_position()
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = _SmaCrossWithSessionVwap(
            int(self.config.short_sma_period),
            int(self.config.long_sma_period),
        )
        self._clear_barriers()
        self._exit_pending = False
        self._deferred_entry = None

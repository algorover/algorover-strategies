from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ha-percentile-ema-bracket-flip"


def percentile_linear_interpolation(values: list[float], percentage: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (percentage / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class HaPercentileEmaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 11
    yellow_ema_length: PositiveInt = 4
    purple_ema_length: PositiveInt = 8
    percentile_upper: PositiveFloat = 78.0
    stop_loss_pct: PositiveFloat = 3.0
    trail_stop_pct: PositiveFloat = 1.5
    short_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaPercentileEmaBracketFlip(Strategy):
    """OHLC4 percentile cross with EMA filter, long bracket and short flip.

    FMZ index 3509 (Heikin-Ashi-Percentile-Interpolation-Trading-Strategy.md).
    Executable Pine uses ``haClose = ohlc4`` (not computed Heikin-Ashi close) for
    signals; long on ``crossover(haClose, p75)`` with ``haClose > yellow EMA``,
    close long on ``crossunder(haClose, yellow EMA)``; short on
    ``crossunder(haClose, purple EMA)``, close short on ``crossover(haClose, p75)``
    with ``haClose > purple EMA``. Long entry sets percent stop and trail.
    Source ``period: 45m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 45m); lengths
    remapped 14→11, 5→4, 10→8.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the Pine cash sizing). An entry signal
    against an open position closes it reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    long stop/trail is kept; the added ``short_stop_loss_pct`` (not in the source)
    closes a short when a completed bar high breaches that percentage above the actual
    average entry price. After a restart without recorded long bracket state, the long
    stop and trail are rebuilt from ``avg_px_open``; a net position without a strategy
    position record is closed. Risk exits latch (cancel open orders, keep closing
    reduce-only) until flat with nothing pending.

    Changelog 2026-08-14: initial port; ohlc4 signal source per Pine literal.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    short loss exit, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: HaPercentileEmaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.yellow_ema_length >= config.purple_ema_length:
            raise ValueError("yellow_ema_length must be less than purple_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("stop_loss_pct", "trail_stop_pct", "short_stop_loss_pct"):
            if not 0.1 <= getattr(config, name) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._yellow = ExponentialMovingAverage(int(config.yellow_ema_length))
        self._purple = ExponentialMovingAverage(int(config.purple_ema_length))
        self._ha_closes: deque[float] = deque(maxlen=int(config.lookback_period))
        self._prev_ha_close: float | None = None
        self._prev_yellow: float | None = None
        self._prev_p75: float | None = None
        self._stop_price = 0.0
        self._trail_stop = 0.0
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), close, is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return

        if signals["close_long"] and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        if signals["close_short"] and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if signals["long"] and not is_long:
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._trail_stop = close * (1.0 - float(self.config.trail_stop_pct) / 100.0)
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self._clear_brackets()
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if not is_long:
            pct = float(self.config.short_stop_loss_pct)
            return high * 100.0 >= entry * (100.0 + pct)
        if self._stop_price <= 0.0:
            # Restart without recorded bracket state: rebuild from the actual average entry.
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._trail_stop = entry * (1.0 - float(self.config.trail_stop_pct) / 100.0)
        self._trail_stop = max(
            self._trail_stop,
            close * (1.0 - float(self.config.trail_stop_pct) / 100.0),
        )
        exit_px = max(self._stop_price, self._trail_stop)
        return exit_px > 0.0 and low <= exit_px

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        ha_close = (o + h + l + c) / 4.0
        self._yellow.update_raw(ha_close)
        self._purple.update_raw(ha_close)
        self._ha_closes.append(ha_close)

        if (
            len(self._ha_closes) < self._ha_closes.maxlen
            or not self._yellow.initialized
            or not self._purple.initialized
        ):
            return None

        p75 = percentile_linear_interpolation(list(self._ha_closes), float(self.config.percentile_upper))
        yellow = float(self._yellow.value)
        purple = float(self._purple.value)
        prev_ha = self._prev_ha_close
        prev_yellow = self._prev_yellow
        prev_p75 = self._prev_p75

        long_sig = short_sig = close_long = close_short = False
        if prev_ha is not None and prev_yellow is not None and prev_p75 is not None:
            long_sig = prev_ha <= prev_p75 and ha_close > p75 and ha_close > yellow
            close_long = prev_ha >= prev_yellow and ha_close < yellow
            short_sig = prev_ha >= purple and ha_close < purple
            close_short = prev_ha <= prev_p75 and ha_close > p75 and ha_close > purple

        self._prev_ha_close = ha_close
        self._prev_yellow = yellow
        self._prev_p75 = p75

        if not trade:
            return None
        return {
            "long": long_sig,
            "short": short_sig,
            "close_long": close_long,
            "close_short": close_short,
        }

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._trail_stop = 0.0

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._yellow.reset()
        self._purple.reset()
        self._ha_closes.clear()
        self._prev_ha_close = None
        self._prev_yellow = None
        self._prev_p75 = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

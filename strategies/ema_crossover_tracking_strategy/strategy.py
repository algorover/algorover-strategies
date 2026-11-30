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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-crossover-tracking-strategy"


class _CloseBasedSuperTrend:
    """Reproduce the source's close-based SuperTrend state machine."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.previous_close: float | None = None
        self.trend = 1

    def update(self, close: float, atr: float) -> int:
        """Update carried bands and return 1 for uptrend or -1 for downtrend."""
        raw_up = close - self.multiplier * atr
        raw_down = close + self.multiplier * atr
        if self.up is None or self.down is None or self.previous_close is None:
            self.up = raw_up
            self.down = raw_down
            self.previous_close = close
            return self.trend

        previous_up = self.up
        previous_down = self.down
        self.up = max(raw_up, previous_up) if self.previous_close > previous_up else raw_up
        self.down = (
            min(raw_down, previous_down)
            if self.previous_close < previous_down
            else raw_down
        )
        if self.trend == -1 and close > previous_down:
            self.trend = 1
        elif self.trend == 1 and close < previous_up:
            self.trend = -1
        self.previous_close = close
        return self.trend

    def reset(self) -> None:
        self.up = None
        self.down = None
        self.previous_close = None
        self.trend = 1


class EmaCrossoverTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 11
    atr_multiplier: PositiveFloat = 3.0
    fast_ema_period: PositiveInt = 20
    slow_ema_period: PositiveInt = 50
    long_enabled: bool = True
    short_enabled: bool = True
    use_wilder_atr: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00099


class EmaCrossoverTrackingStrategy(Strategy):
    """Trade EMA-aligned SuperTrend regimes with symmetric position exits.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision (``initial_capital x leverage x order_fraction``; the
    preset maps the legacy fixed 1 SOL at the benchmark-window median close) against
    the Runtime exposure snapshot. A regime flip closes the old side reduce-only and
    opens the enabled opposite side only once flat with no working orders.
    Migration-added loss exit (not in the source): ``stop_loss_pct`` from the actual
    average fill, checked on completed bar lows (long) / highs (short) and derived from
    the cached position on every bar, so a restarted position is protected without
    stored state. The stop cancels open orders and latches reduce-only closes until
    actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flips,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaCrossoverTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        atr_type = (
            MovingAverageType.WILDER
            if config.use_wilder_atr
            else MovingAverageType.SIMPLE
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=atr_type)
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._supertrend = _CloseBasedSuperTrend(config.atr_multiplier)
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trend = self._update_indicators(bar)
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if trend is None or self._has_pending_orders():
            return

        long_signal, short_signal = self._entry_signals(trend)
        close = bar.close.as_double()

        # A regime flip always exits the current side, even when the other side is disabled.
        if is_long:
            if trend == -1:
                if short_signal:
                    self._reverse(OrderSide.SELL, close)
                else:
                    self.close_all_positions(instrument_id, reduce_only=True)
            return
        if is_short:
            if trend == 1:
                if long_signal:
                    self._reverse(OrderSide.BUY, close)
                else:
                    self.close_all_positions(instrument_id, reduce_only=True)
            return
        if long_signal:
            self._enter(OrderSide.BUY, close)
        elif short_signal:
            self._enter(OrderSide.SELL, close)

    def _entry_signals(self, trend: int) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for the completed bar's regime."""
        long_signal = (
            self.config.long_enabled
            and trend == 1
            and self.fast_ema.value >= self.slow_ema.value
        )
        short_signal = (
            self.config.short_enabled
            and trend == -1
            and self.fast_ema.value <= self.slow_ema.value
        )
        return bool(long_signal), bool(short_signal)

    def _update_indicators(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        if not self.atr.initialized:
            return None
        trend = self._supertrend.update(close, self.atr.value)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return None
        return trend

    # ------------------------------------------------------------ risk exits

    def on_position_closed(self, event) -> None:
        if self._exit_pending:
            if not self._open_positions() and not self._has_pending_orders():
                self._exit_pending = False
            return
        self._try_pending_entry()

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only once flat with nothing pending."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._supertrend.reset()
        self._exit_pending = False
        self._pending_entry = None

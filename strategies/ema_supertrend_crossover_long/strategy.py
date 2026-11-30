from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-supertrend-crossover-long"


class _SourceSupertrend:
    """Reproduce the source band carry and direction switching rules."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.previous_up: float | None = None
        self.previous_down: float | None = None
        self.previous_close: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float, atr: float) -> int:
        """Update the bands and return 1 for bullish or -1 for bearish."""
        midpoint = (high + low) / 2.0
        raw_up = midpoint - self.multiplier * atr
        raw_down = midpoint + self.multiplier * atr

        if (
            self.previous_up is None
            or self.previous_down is None
            or self.previous_close is None
        ):
            up = raw_up
            down = raw_down
        else:
            up = (
                max(raw_up, self.previous_up)
                if self.previous_close > self.previous_up
                else raw_up
            )
            down = (
                min(raw_down, self.previous_down)
                if self.previous_close < self.previous_down
                else raw_down
            )
            if self.direction == -1 and close > self.previous_down:
                self.direction = 1
            elif self.direction == 1 and close < self.previous_up:
                self.direction = -1

        self.previous_up = up
        self.previous_down = down
        self.previous_close = close
        return self.direction

    def reset(self) -> None:
        self.previous_up = None
        self.previous_down = None
        self.previous_close = None
        self.direction = 1


class _CloseEmaCross:
    """Track Pine-style close crossovers against the current EMA value."""

    def __init__(self) -> None:
        self.previous_close: float | None = None
        self.previous_ema: float | None = None

    def update(self, close: float, ema: float) -> tuple[bool, bool]:
        """Return the crossover and crossunder flags in that order."""
        crossed_up = (
            self.previous_close is not None
            and self.previous_ema is not None
            and close > ema
            and self.previous_close <= self.previous_ema
        )
        crossed_down = (
            self.previous_close is not None
            and self.previous_ema is not None
            and close < ema
            and self.previous_close >= self.previous_ema
        )
        self.previous_close = close
        self.previous_ema = ema
        return crossed_up, crossed_down

    def reset(self) -> None:
        self.previous_close = None
        self.previous_ema = None


class EmaSupertrendCrossoverLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    supertrend_multiplier: PositiveFloat = 3.0
    supertrend_period: PositiveInt = 10
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaSupertrendCrossoverLong(Strategy):
    """Enter long on a bullish EMA crossover and exit on a bearish crossunder.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar's low breaches the percentage below the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with no
    pending orders. A net long without a strategy position record (e.g. after a restart)
    is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: EmaSupertrendCrossoverLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(
            config.supertrend_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.ema = ExponentialMovingAverage(config.ema_length)
        self._supertrend = _SourceSupertrend(config.supertrend_multiplier)
        self._ema_cross = _CloseEmaCross()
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_signal, sell_signal = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if not self.atr.initialized or not self.ema.initialized or self._has_pending():
            return

        if sell_signal and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy_signal and not is_long:
            self._enter_long(bar.close.as_double())

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return source-equivalent buy and sell signals."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self.ema.update_raw(close)
        if not self.atr.initialized or not self.ema.initialized:
            return False, False

        direction = self._supertrend.update(high, low, close, self.atr.value)
        crossed_up, crossed_down = self._ema_cross.update(close, self.ema.value)
        return crossed_up and direction == 1, crossed_down and direction == -1

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.ema.reset()
        self._supertrend.reset()
        self._ema_cross.reset()
        self._exit_pending = False

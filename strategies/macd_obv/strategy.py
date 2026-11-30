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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-obv"


def zero_cross(previous: float, current: float) -> tuple[bool, bool]:
    """Return ``(crossed_above, crossed_below)`` for the zero threshold."""
    return previous <= 0.0 < current, previous >= 0.0 > current


class MacdObvConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdObv(Strategy):
    """Trade long when the MACD histogram of cumulative OBV crosses zero.

    The FMZ source uses one-hour bars, opens only long positions when the
    histogram crosses above zero, and closes the long when it crosses below
    zero. Its stop entry at the signal close is represented by a market order
    submitted after the completed signal bar, which is the bar engine's next
    executable order. The source date inputs are omitted because they are not
    connected to either signal condition.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The source has no loss exit; a
    percent stop from the actual average entry is added (restart-safe; a net position
    without a strategy position record is closed) and latches (cancel open orders, keep
    closing reduce-only) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, added average-entry
    percent stop and exit latch.
    """

    def __init__(self, config: MacdObvConfig) -> None:
        super().__init__(config)
        if int(config.fast_length) >= int(config.slow_length):
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_length))
        self._signal_ema = ExponentialMovingAverage(int(config.signal_length))
        self._obv = 0.0
        self._previous_close: float | None = None
        self._previous_delta: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double(), data.volume.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_delta = self._previous_delta
        current_delta = self._advance(bar.close.as_double(), bar.volume.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if previous_delta is None or current_delta is None or self._has_pending_orders():
            return

        crossed_above, crossed_below = zero_cross(previous_delta, current_delta)
        if crossed_below and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif crossed_above and not is_long:
            self._enter_long(bar.close.as_double())

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return low * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, close: float, volume: float) -> float | None:
        """Advance OBV and its MACD, returning the initialized histogram."""
        if self._previous_close is not None:
            if close > self._previous_close:
                self._obv += volume
            elif close < self._previous_close:
                self._obv -= volume
        self._previous_close = close

        self._fast_ema.update_raw(self._obv)
        self._slow_ema.update_raw(self._obv)
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None

        macd = float(self._fast_ema.value) - float(self._slow_ema.value)
        self._signal_ema.update_raw(macd)
        if not self._signal_ema.initialized:
            return None

        delta = macd - float(self._signal_ema.value)
        self._previous_delta = delta
        return delta

    def _has_pending_orders(self) -> bool:
        return self._has_pending()

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema.reset()
        self._obv = 0.0
        self._previous_close = None
        self._previous_delta = None
        self._exit_pending = False

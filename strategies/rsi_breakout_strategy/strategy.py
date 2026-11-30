from __future__ import annotations

from collections import deque
from datetime import UTC
from datetime import date
from datetime import datetime
from datetime import time
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-breakout-strategy"


class RSIBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ daily-extreme RSI breakout rules."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    vwma_period: PositiveInt = 20
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class RSIBreakoutStrategy(Strategy):
    """Trade daily high and low extensions confirmed by RSI and candle direction.

    Session checks use UTC because the FMZ source is configured for Binance.
    The strategy evaluates each completed source bar and exits on the first bar
    observed at or after the source session cutoff.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed ``trade_size``
    of one unit). The VWMA and session-cutoff closes are kept. The source has no loss exit
    anchored to the entry, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    The RSI threshold is compared with the Nautilus 0-1 RSI value exactly as in the port
    (unchanged signal logic).
    """

    SESSION_START = time(9, 15)
    ENTRY_START = time(10, 15)
    ENTRY_END = time(15, 10)

    def __init__(self, config: RSIBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self._vwma_values: deque[tuple[float, float]] = deque(maxlen=config.vwma_period)
        self._session_date: date | None = None
        self._daily_high: float | None = None
        self._daily_low: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        self._update_state(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if not self.rsi.initialized or len(self._vwma_values) < self.config.vwma_period:
            return

        vwma = self._vwma()
        if (is_long and close < vwma) or (is_short and close > vwma) or self._exit_due(bar_time):
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if is_long or is_short or not self._entry_allowed(bar_time):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        side = self._entry_side(
            high=high,
            low=low,
            open_price=open_price,
            close=close,
            rsi_value=self.rsi.value,
        )
        if side is not None:
            self._enter(side, close)

    def _update_state(self, bar: Bar) -> None:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._session_date != bar_time.date():
            self._session_date = bar_time.date()
            self._daily_high = None
            self._daily_low = None
        if bar_time.time() >= self.SESSION_START:
            self._daily_high = high if self._daily_high is None else max(self._daily_high, high)
            self._daily_low = low if self._daily_low is None else min(self._daily_low, low)

        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self.rsi.update_raw(close)
        self._vwma_values.append((close, volume))

    def _vwma(self) -> float:
        """Return the volume-weighted mean, or the plain mean for zero volume."""

        weighted_sum = sum(close * volume for close, volume in self._vwma_values)
        volume_sum = sum(volume for _, volume in self._vwma_values)
        if volume_sum > 0:
            return weighted_sum / volume_sum
        return sum(close for close, _ in self._vwma_values) / len(self._vwma_values)

    def _entry_side(
        self,
        *,
        high: float,
        low: float,
        open_price: float,
        close: float,
        rsi_value: float,
    ) -> OrderSide | None:
        if self._daily_high is not None:
            if high == self._daily_high and rsi_value > self.config.rsi_threshold and close > open_price:
                return OrderSide.BUY
        if self._daily_low is not None:
            if low == self._daily_low and rsi_value < self.config.rsi_threshold and close < open_price:
                return OrderSide.SELL
        return None

    @classmethod
    def _entry_allowed(cls, bar_time: datetime) -> bool:
        return cls.ENTRY_START <= bar_time.time() <= cls.ENTRY_END

    @classmethod
    def _exit_due(cls, bar_time: datetime) -> bool:
        return bar_time.time() > cls.ENTRY_END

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
        return True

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._vwma_values.clear()
        self._session_date = None
        self._daily_high = None
        self._daily_low = None
        self._exit_pending = False

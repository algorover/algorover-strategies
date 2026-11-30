from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-average-reversion"


class RsiAverageReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 50
    long_exit_threshold: PositiveFloat = 0.65
    short_exit_threshold: PositiveFloat = 0.35
    allow_long_entries: bool = True
    allow_short_entries: bool = True
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _WilderRsi:
    """Incremental Wilder RSI with the same seed convention as Pine ``ta.rsi``."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._seed_gains: deque[float] = deque(maxlen=period)
        self._seed_losses: deque[float] = deque(maxlen=period)
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None

        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return None
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        if self._average_gain == 0.0 and self._average_loss == 0.0:
            return 0.5
        if self._average_loss == 0.0:
            return 1.0
        relative_strength = self._average_gain / self._average_loss
        return 1.0 - 1.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


class RsiAverageReversion(Strategy):
    """Trade strict midpoint crossings of the mean of six Wilder RSI series.

    The source runs on daily bars and averages RSI for OHLC4, close, open, high,
    HL2, and HLC3. A crossing above 0.5 enters long and closes short; a crossing
    below 0.5 enters short and closes long. Threshold exits remain independent
    of the opposite-side entry setting.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The midpoint/threshold exits and the close-first reversal are
    kept; the reversal entry opens only once flat with nothing pending. The source has no
    loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending and drop any
    pending reversal.
    """

    def __init__(self, config: RsiAverageReversionConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.long_exit_threshold > 1.0:
            raise ValueError("long_exit_threshold must be <= 1")
        if config.short_exit_threshold > 1.0:
            raise ValueError("short_exit_threshold must be <= 1")
        if config.short_exit_threshold >= config.long_exit_threshold:
            raise ValueError("short_exit_threshold must be below long_exit_threshold")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsis = [_WilderRsi(int(config.rsi_period)) for _ in range(6)]
        self._previous_average: float | None = None
        self._pending_reversal: OrderSide | None = None
        self._latest_price: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        result = self._advance(bar)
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
        if result is None:
            return

        average, long_signal, short_signal = result
        self._latest_price = bar.close.as_double()

        if not is_long and not is_short and self._pending_reversal is not None:
            if not self._has_pending():
                side = self._pending_reversal
                self._pending_reversal = None
                self._enter(side, self._latest_price)
            return

        if is_long and self.config.allow_long_entries and (
            average >= self.config.long_exit_threshold or short_signal
        ):
            if short_signal and self.config.allow_short_entries:
                self._pending_reversal = OrderSide.SELL
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if is_short and self.config.allow_short_entries and (
            average <= self.config.short_exit_threshold or long_signal
        ):
            if long_signal and self.config.allow_long_entries:
                self._pending_reversal = OrderSide.BUY
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if is_long or is_short or self._has_pending():
            return
        if long_signal and self.config.allow_long_entries:
            self._enter(OrderSide.BUY, self._latest_price)
        elif short_signal and self.config.allow_short_entries:
            self._enter(OrderSide.SELL, self._latest_price)

    def on_position_closed(self, event) -> None:
        """Complete a signaled reversal after the reduce-only close has filled."""
        if self._pending_reversal is None or self._latest_price is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending():
            # Keep the reversal for the next bar's flat path; never open beside the old side.
            return
        side = self._pending_reversal
        self._pending_reversal = None
        self._enter(side, self._latest_price)

    def _advance(self, bar: Bar) -> tuple[float, bool, bool] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = (
            (open_price + high + low + close) / 4.0,
            close,
            open_price,
            high,
            (high + low) / 2.0,
            (high + low + close) / 3.0,
        )
        current = [indicator.update(value) for indicator, value in zip(self._rsis, values)]
        if any(value is None for value in current):
            return None

        average = sum(float(value) for value in current) / len(current)
        previous = self._previous_average
        self._previous_average = average
        if previous is None:
            return average, False, False
        long_signal = average > 0.5 and previous < 0.5
        short_signal = average < 0.5 and previous > 0.5
        return average, long_signal, short_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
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
        self._pending_reversal = None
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for indicator in self._rsis:
            indicator.reset()
        self._previous_average = None
        self._pending_reversal = None
        self._latest_price = None
        self._exit_pending = False

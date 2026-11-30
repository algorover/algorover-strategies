from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRma:
    """Calculate Pine Script's recursive moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the initialized average, if available."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineAdx:
    """Reproduce the directional movement and ADX calculation from Pine v2."""

    def __init__(self, di_period: int, adx_period: int) -> None:
        self.true_range = WilderRma(di_period)
        self.plus_movement = WilderRma(di_period)
        self.minus_movement = WilderRma(di_period)
        self.adx = WilderRma(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.last_true_range: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ADX after both Wilder windows have initialized."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        self.last_true_range = true_range
        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        denominator = smoothed_range if smoothed_range != 0.0 else 1.0
        plus_di = 100.0 * smoothed_plus / denominator
        minus_di = 100.0 * smoothed_minus / denominator
        directional_sum = plus_di + minus_di
        dx_denominator = directional_sum if directional_sum != 0.0 else 1.0
        return self.adx.update(100.0 * abs(plus_di - minus_di) / dx_denominator)


class PineRsi:
    """Calculate Pine v2 RSI using Wilder averages of close changes."""

    def __init__(self, period: int) -> None:
        self.gains = WilderRma(period)
        self.losses = WilderRma(period)
        self.previous_close: float | None = None

    def update(self, close: float) -> float | None:
        """Return RSI after the source period has initialized."""
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_gain = self.gains.update(max(change, 0.0))
        average_loss = self.losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else None
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


@dataclass(frozen=True)
class SignalDecision:
    """Return one bar's entry, immediate exit, and stop replacement instructions."""

    enter_long: bool = False
    close_long: bool = False
    stop_kind: str | None = None
    stop_value: float | None = None


def evaluate_source_logic(
    current_sma: float,
    previous_sma: float,
    adx_change: float,
    entry_rsi: float,
    exit_rsi: float,
    true_range: float,
) -> SignalDecision:
    """Return the exact strict comparisons and same-bar stop precedence from FMZ."""
    enter_long = current_sma > previous_sma and (
        (adx_change > 0.2 and entry_rsi < 85.0)
        or (adx_change > 0.0 and adx_change < 0.2 and entry_rsi < 50.0)
    )
    close_long = exit_rsi > 75.0 and adx_change > 0.0 and adx_change < 0.2

    stop_kind: str | None = None
    stop_value: float | None = None
    if exit_rsi > 75.0 and adx_change > 0.2:
        stop_kind = "ENTRY_PLUS_TR"
        stop_value = true_range
    # Pine executes this later call with the same exit ID, so it replaces the first stop.
    if current_sma < previous_sma:
        stop_kind = "ABSOLUTE"
        stop_value = current_sma
    return SignalDecision(enter_long, close_long, stop_kind, stop_value)


class SignalEngine:
    """Evaluate the source strategy's hard-coded trading expressions."""

    def __init__(self) -> None:
        self.adx = PineAdx(di_period=14, adx_period=14)
        self.rsi_entry = PineRsi(period=14)
        self.rsi_exit = PineRsi(period=9)
        self.closes: deque[float] = deque(maxlen=21)
        self.previous_adx: float | None = None

    def update(self, high: float, low: float, close: float) -> SignalDecision:
        """Return the completed-bar decision without applying position state."""
        adx = self.adx.update(high, low, close)
        rsi_entry = self.rsi_entry.update(close)
        rsi_exit = self.rsi_exit.update(close)
        self.closes.append(close)
        if adx is None or self.previous_adx is None or len(self.closes) < 21:
            if adx is not None:
                self.previous_adx = adx
            return SignalDecision()

        current_sma = sum(list(self.closes)[1:]) / 20
        previous_sma = sum(list(self.closes)[:-1]) / 20
        adx_change = adx - self.previous_adx
        self.previous_adx = adx

        if rsi_entry is None or rsi_exit is None or self.adx.last_true_range is None:
            return SignalDecision()
        return evaluate_source_logic(
            current_sma=current_sma,
            previous_sma=previous_sma,
            adx_change=adx_change,
            entry_rsi=rsi_entry,
            exit_rsi=rsi_exit,
            true_range=self.adx.last_true_range,
        )


STRATEGY_SLUG = "rsi-tracking-adx-strategy"


class RsiTrackingAdxStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 428853 daily RSI and ADX strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    # These source inputs control only the plotted ADX; trading expressions use 14 directly.
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00079


class RsiTrackingAdxStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 428853.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1.0 HYPE ``trade_size`` maps to
    ``order_fraction``). The added ``stop_loss_pct`` loss exit (not in the source; the
    source conditional stop is kept) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: RsiTrackingAdxStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source one-day timeframe")
        self.instrument: Instrument | None = None
        self.signals = SignalEngine()
        self.pending_stop: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or is_short or self._loss_exit_hit(
                entry, bar.high.as_double(), bar.low.as_double(), is_long=True,
            ):
                self._exit_pending = True
        if self._exit_pending:
            self.pending_stop = None
            if self._latch_exit(in_position):
                return
            is_long = False
        if is_long and self.pending_stop is not None and bar.low.as_double() <= self.pending_stop:
            self._close_long()
            return

        if self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if decision.close_long:
                self._close_long()
                return
            self._replace_stop(decision)
            return
        self.pending_stop = None
        if decision.enter_long:
            self._submit_entry(bar.close.as_double())

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update all source indicators and return the completed-bar decision."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _replace_stop(self, decision: SignalDecision) -> None:
        """Replace the persistent source exit stop when its condition executes."""
        if decision.stop_kind == "ABSOLUTE":
            self.pending_stop = decision.stop_value
        elif decision.stop_kind == "ENTRY_PLUS_TR" and decision.stop_value is not None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                self.pending_stop = float(positions[0].avg_px_open) + 4.0 * decision.stop_value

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, price: float) -> None:
        """Submit the source strategy's single long entry through managed sizing."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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

    def _close_long(self) -> None:
        """Cancel source-owned orders and close the current long position."""
        self.pending_stop = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._close_long()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = SignalEngine()
        self.pending_stop = None
        self._exit_pending = False

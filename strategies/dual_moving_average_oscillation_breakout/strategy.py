from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-oscillation-breakout"

@dataclass(frozen=True)
class BarSignal:
    """Signals calculated from one completed source bar."""

    long: bool
    short: bool
    fast_rsi: float | None
    trend: int | None


class SignalCalculator:
    """Reproduce the recursive Pine calculations without look-ahead."""

    def __init__(self, period: int) -> None:
        if not 2 <= period <= 200:
            raise ValueError("period must be between 2 and 200")
        self.period = period
        self._closes: deque[float] = deque(maxlen=period)
        self._mac_closes: deque[float] = deque(maxlen=10)
        self._distances: deque[float] = deque(maxlen=period)
        self._crypto_distances: deque[float] = deque(maxlen=100)
        self._gain_seed: deque[float] = deque(maxlen=2)
        self._loss_seed: deque[float] = deque(maxlen=2)
        self._fast_up: float | None = None
        self._fast_down: float | None = None
        self._previous_close: float | None = None
        self._previous_body_low: float | None = None
        self._previous_body_high: float | None = None
        self.trend: int | None = None

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        use_color_bar: bool,
        use_crypto_bottom: bool,
        use_rsi: bool,
        use_min_max: bool,
    ) -> BarSignal:
        """Update state and return the signals for the current completed bar."""
        fast_rsi = self._update_fast_rsi(close)
        self._mac_closes.append(close)
        crypto_deviation: float | None = None
        if len(self._mac_closes) == 10:
            mac = sum(self._mac_closes) / 10.0
            crypto_deviation = abs(close - mac)
            self._crypto_distances.append(crypto_deviation)

        self._closes.append(close)
        center = (max(self._closes) + min(self._closes)) / 2.0
        self._distances.append(abs(close - center))
        distance_average = (
            sum(self._distances) / self.period
            if len(self._distances) == self.period
            else None
        )

        body_low = min(open_price, close)
        body_high = max(open_price, close)
        up = False
        down = False
        if distance_average is not None:
            upper = center + distance_average
            lower = center - distance_average
            if close < lower and high < upper:
                self.trend = -1
            elif close > upper and low > lower:
                self.trend = 1

            lower_body = self._previous_body_low is not None and body_low < self._previous_body_low
            higher_body = (
                self._previous_body_high is not None and body_high > self._previous_body_high
            )
            up = bool(
                self.trend == 1
                and ((close < open_price or not use_color_bar) or close < upper)
                and (lower_body or not use_min_max)
            )
            down = bool(
                self.trend == -1
                and ((close > open_price or not use_color_bar) or close > lower)
                and (higher_body or not use_min_max)
            )

        crypto_average = (
            sum(self._crypto_distances) / 100.0
            if len(self._crypto_distances) == 100
            else None
        )
        lower_body = self._previous_body_low is not None and body_low < self._previous_body_low
        crypto_bottom = bool(
            use_crypto_bottom
            and crypto_deviation is not None
            and crypto_average is not None
            and fast_rsi is not None
            and close < open_price
            and crypto_deviation > crypto_average * 3.0
            and lower_body
            and fast_rsi < 10.0
        )
        rsi_bottom = bool(use_rsi and fast_rsi is not None and fast_rsi < 5.0)

        self._previous_body_low = body_low
        self._previous_body_high = body_high
        return BarSignal(long=up or crypto_bottom or rsi_bottom, short=down, fast_rsi=fast_rsi, trend=self.trend)

    def _update_fast_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._fast_up is None or self._fast_down is None:
            self._gain_seed.append(gain)
            self._loss_seed.append(loss)
            if len(self._gain_seed) < 2:
                return None
            self._fast_up = sum(self._gain_seed) / 2.0
            self._fast_down = sum(self._loss_seed) / 2.0
        else:
            self._fast_up = (self._fast_up + gain) / 2.0
            self._fast_down = (self._fast_down + loss) / 2.0

        if self._fast_down == 0.0:
            return 100.0
        if self._fast_up == 0.0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + self._fast_up / self._fast_down))


def select_entry_action(
    *,
    signal: BarSignal,
    allow_long: bool,
    allow_short: bool,
) -> str | None:
    """Return the effective entry action, preserving Pine statement order."""
    action = "LONG" if signal.long and allow_long else None
    if signal.short and allow_short:
        action = "SHORT"
    return action


class DualMovingAverageOscillationBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual-band oscillation breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    allow_long: bool = True
    allow_short: bool = True
    use_color_bar: bool = True
    use_crypto_bottom: bool = True
    use_rsi: bool = True
    use_min_max: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 110
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageOscillationBreakout(Strategy):
    """Trade the FMZ price-channel, deviation-band, and fast-RSI signals.

    The source has no stop-loss or take-profit; enabled opposite signals reverse
    positions, matching the zero-pyramiding source. Opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot. A
    reversal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replaces free-balance
    notional_fraction sizing), close-then-open reversal, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: DualMovingAverageOscillationBreakoutConfig) -> None:
        super().__init__(config)
        if not 2 <= config.period <= 200:
            raise ValueError("period must be between 2 and 200")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short must enable at least one side")
        required_bars = max(config.period, 109)
        required_warmup = config.bar_type.spec.timedelta * required_bars
        available_warmup = timedelta(days=config.warmup_days)
        if available_warmup < required_warmup:
            raise ValueError(
                f"warmup_days only provides {available_warmup}, need at least {required_warmup}",
            )
        self.instrument: Instrument | None = None
        self._signals = SignalCalculator(config.period)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal_state(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return
        action = select_entry_action(
            signal=signal,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if action == "LONG" and not is_long:
            side = OrderSide.BUY
        elif action == "SHORT" and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _update_signal_state(self, bar: Bar) -> BarSignal:
        return self._signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            use_color_bar=self.config.use_color_bar,
            use_crypto_bottom=self.config.use_crypto_bottom,
            use_rsi=self.config.use_rsi,
            use_min_max=self.config.use_min_max,
        )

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
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._signals = SignalCalculator(self.config.period)
        self._exit_pending = False
        self._deferred_entry = None

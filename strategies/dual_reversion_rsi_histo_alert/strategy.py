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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-reversion-rsi-histo-alert"


class DualReversionRsiHistoAlertStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_length: PositiveInt = 3
    stochastic_level: float = 50.0
    rsi_period: PositiveInt = 13
    rsi_buy_alert_level: float = -10.0
    rsi_sell_alert_level: float = 10.0
    rsi_histo_modify: PositiveFloat = 1.5
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 16
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _SourceIndicators:
    """Calculate the Pine stochastic and Wilder RSI series from bar values."""

    def __init__(self, config: DualReversionRsiHistoAlertStrategyConfig) -> None:
        self.stochastic_length = int(config.stochastic_length)
        self.k_smoothing = int(config.stochastic_k_smoothing)
        self.d_length = int(config.stochastic_d_length)
        self.rsi_period = int(config.rsi_period)
        self.highs: deque[float] = deque(maxlen=self.stochastic_length)
        self.lows: deque[float] = deque(maxlen=self.stochastic_length)
        self.closes: deque[float] = deque(maxlen=3)
        self.raw_stochastic: deque[float] = deque(maxlen=self.k_smoothing)
        self.fast_stochastic: deque[float] = deque(maxlen=self.d_length)
        self._previous_close: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, *, high: float, low: float, close: float) -> tuple[float | None, float | None, float | None]:
        """Return fast stochastic, slow stochastic, and Wilder RSI."""
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        fast: float | None = None
        slow: float | None = None
        if len(self.highs) == self.stochastic_length:
            highest = max(self.highs)
            lowest = min(self.lows)
            raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self.raw_stochastic.append(raw)
            if len(self.raw_stochastic) == self.k_smoothing:
                fast = sum(self.raw_stochastic) / self.k_smoothing
                self.fast_stochastic.append(fast)
                if len(self.fast_stochastic) == self.d_length:
                    slow = sum(self.fast_stochastic) / self.d_length

        rsi = self._update_rsi(close)
        return fast, slow, rsi

    def close_triplet(self) -> tuple[float, float, float] | None:
        if len(self.closes) < 3:
            return None
        return self.closes[0], self.closes[1], self.closes[2]

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < self.rsi_period:
                return None
            self._average_gain = sum(self._rsi_seed_gains) / self.rsi_period
            self._average_loss = sum(self._rsi_seed_losses) / self.rsi_period
        else:
            weight = self.rsi_period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_period
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_period

        if self._average_loss == 0.0:
            return 100.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.raw_stochastic.clear()
        self.fast_stochastic.clear()
        self._previous_close = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


class DualReversionRsiHistoAlertStrategy(Strategy):
    """Combine persistent 123-reversal and modified-RSI signals on daily bars.

    A position is held only while both source components agree. Disagreement
    closes the position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Opposite agreement closes the position reduce-only first
    and defers the replacement entry until ``on_position_closed`` proves the account flat
    with no pending orders (the source submitted close and entry together on one bar).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed daily bar breaches the percentage from the actual average entry price and
    latches (cancel open orders, keep closing) until flat with nothing pending; the
    stopped side is not re-entered until the combined state leaves that side.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and same-side re-entry block after a stop;
    position state is read from the portfolio instead of a local mirror.
    """

    def __init__(self, config: DualReversionRsiHistoAlertStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicators = _SourceIndicators(config)
        self._reversal_state = 0
        self._rsi_state = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_signal = 0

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
            self._update_source_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_source_state(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None or self._has_pending():
            return

        if self._blocked_signal and signal != self._blocked_signal:
            self._blocked_signal = 0
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._blocked_signal:
            # Same side as the stopped position: wait until the combined state leaves it.
            return

        close = bar.close.as_double()
        if signal == 1 and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif signal == -1 and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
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

    @staticmethod
    def reversal_signal(
        *,
        close_two_back: float,
        close_previous: float,
        close: float,
        fast: float,
        slow: float,
        level: float,
        previous: int,
    ) -> int:
        """Apply the source predicates in their original ordered branches."""
        if close_two_back < close_previous and close > close_previous and fast < slow and fast > level:
            return 1
        if close_two_back > close_previous and close < close_previous and fast > slow and fast < level:
            return -1
        return previous

    @staticmethod
    def rsi_signal(
        *,
        rsi: float,
        buy_alert_level: float,
        sell_alert_level: float,
        histo_modify: float,
        previous: int,
    ) -> int:
        """Apply the source's ordered modified-RSI comparisons."""
        modified_rsi = (rsi - 50.0) * histo_modify
        if modified_rsi > buy_alert_level:
            return 1
        if modified_rsi < sell_alert_level:
            return -1
        return previous

    @staticmethod
    def combined_signal(*, reversal: int, rsi: int, reverse: bool) -> int:
        """Return agreement direction, optionally applying the source reversal."""
        signal = reversal if reversal == rsi else 0
        return -signal if reverse else signal

    def _update_source_state(self, bar: Bar) -> int | None:
        fast, slow, rsi = self._indicators.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        closes = self._indicators.close_triplet()
        if fast is None or slow is None or rsi is None or closes is None:
            return None
        self._reversal_state = self.reversal_signal(
            close_two_back=closes[0],
            close_previous=closes[1],
            close=closes[2],
            fast=fast,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_state,
        )
        self._rsi_state = self.rsi_signal(
            rsi=rsi,
            buy_alert_level=float(self.config.rsi_buy_alert_level),
            sell_alert_level=float(self.config.rsi_sell_alert_level),
            histo_modify=float(self.config.rsi_histo_modify),
            previous=self._rsi_state,
        )
        return self.combined_signal(
            reversal=self._reversal_state,
            rsi=self._rsi_state,
            reverse=self.config.reverse,
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._indicators.reset()
        self._reversal_state = 0
        self._rsi_state = 0
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0

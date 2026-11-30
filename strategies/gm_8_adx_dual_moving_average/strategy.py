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


STRATEGY_SLUG = "gm-8-adx-dual-moving-average"


@dataclass(frozen=True)
class BarSignal:
    """Describe the entry and exit decisions produced by one completed bar."""

    entry: str | None
    exit_long: bool
    exit_short: bool


class SignalEngine:
    """Reproduce the source SMA, EMA, crossover, and manual ADX calculations."""

    def __init__(
        self,
        gm_period: int,
        second_ema_period: int,
        adx_period: int,
        adx_threshold: float,
    ) -> None:
        self.gm_period = gm_period
        self.second_ema_period = second_ema_period
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        history_size = max(gm_period + 1, adx_period + 1)
        self.highs: deque[float] = deque(maxlen=history_size)
        self.lows: deque[float] = deque(maxlen=history_size)
        self.closes: deque[float] = deque(maxlen=history_size)
        self.ema: float | None = None
        self.previous_close: float | None = None
        self.previous_gm: float | None = None

    def update(self, high: float, low: float, close: float) -> BarSignal | None:
        """Return the source decisions once every required series is initialized."""
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        alpha = 2.0 / (self.second_ema_period + 1.0)
        self.ema = close if self.ema is None else alpha * close + (1.0 - alpha) * self.ema

        gm = None
        if len(self.closes) >= self.gm_period:
            gm = sum(list(self.closes)[-self.gm_period :]) / self.gm_period
        adx_value = self._manual_adx()
        if gm is None:
            self.previous_close = close
            return None

        crossed_above = (
            self.previous_close is not None
            and self.previous_gm is not None
            and self.previous_close <= self.previous_gm
            and close > gm
        )
        crossed_below = (
            self.previous_close is not None
            and self.previous_gm is not None
            and self.previous_close >= self.previous_gm
            and close < gm
        )
        self.previous_close = close
        self.previous_gm = gm
        if adx_value is None:
            return None

        entry = None
        if crossed_above and close > self.ema and adx_value > self.adx_threshold:
            entry = "LONG"
        elif crossed_below and close < self.ema and adx_value > self.adx_threshold:
            entry = "SHORT"
        return BarSignal(entry=entry, exit_long=crossed_below, exit_short=crossed_above)

    def _manual_adx(self) -> float | None:
        """Return the source's signed unsmoothed directional ratio.

        Pine indexes the loop from one bar ago toward older bars. The unusual
        ordering and the absence of absolute values are intentional source behavior.
        """
        if len(self.closes) < self.adx_period + 1:
            return None
        highs = list(self.highs)
        lows = list(self.lows)
        closes = list(self.closes)
        true_range_sum = 0.0
        plus_dm_sum = 0.0
        minus_dm_sum = 0.0
        for offset in range(1, self.adx_period + 1):
            index = -offset - 1
            newer_index = -offset
            true_range = highs[index] - lows[index]
            true_range = max(true_range, highs[index] - closes[newer_index])
            true_range = max(true_range, lows[index] - closes[newer_index])
            true_range_sum += true_range
            high_change = highs[index] - highs[newer_index]
            low_change = lows[newer_index] - lows[index]
            plus_dm_sum += high_change if high_change > low_change and high_change > 0.0 else 0.0
            minus_dm_sum += low_change if low_change > high_change and low_change > 0.0 else 0.0
        if true_range_sum == 0.0:
            return 0.0
        plus_di = plus_dm_sum / true_range_sum * 100.0
        minus_di = minus_dm_sum / true_range_sum * 100.0
        directional_sum = plus_di + minus_di
        return 100.0 * (plus_di - minus_di) / (directional_sum if directional_sum != 0.0 else 1.0)


class Gm8AdxDualMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 449941 daily-bar strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    gm_period: PositiveInt = 15
    second_ema_period: PositiveInt = 59
    adx_period: PositiveInt = 8
    adx_threshold: float = 34.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0074407
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0098


class Gm8AdxDualMovingAverage(Strategy):
    """Faithful bar-based migration of FMZ strategy 449941.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source fixed 0.4 ETH size maps to ``order_fraction``
    at the benchmark-window median price. An opposite crossover closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Gm8AdxDualMovingAverageConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source one-day timeframe")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Return an empty signal engine configured with source parameters."""
        return SignalEngine(
            gm_period=self.config.gm_period,
            second_ema_period=self.config.second_ema_period,
            adx_period=self.config.adx_period,
            adx_threshold=self.config.adx_threshold,
        )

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
        signal = self._update_signal(bar)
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
        if signal is None or self._has_pending_orders():
            return
        closing = (signal.exit_long and is_long) or (signal.exit_short and is_short)
        if closing:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if signal.entry is None:
            return
        if (signal.entry == "LONG" and is_long) or (signal.entry == "SHORT" and is_short):
            return
        side = OrderSide.BUY if signal.entry == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Reverse only after the opposite position is actually closed.
            self._deferred_entry = (side, close)
            if not closing:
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
        """Check the loss exit from the actual average entry price (restart safe)."""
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

    def _update_signal(self, bar: Bar) -> BarSignal | None:
        """Update source calculations and return the decisions for one completed bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit a managed-size market entry."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None

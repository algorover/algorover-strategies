from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "relative-strength-index-divergences-libertus"


SignalSide = Literal[-1, 0, 1]


class DivergenceTracker:
    """Track Pine-compatible rolling RSI extremes and emit divergence entries."""

    def __init__(self, lookback: int) -> None:
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self._rsi_window: deque[float] = deque(maxlen=lookback)
        self._max_prices: deque[float] = deque(maxlen=2)
        self._min_prices: deque[float] = deque(maxlen=2)
        self._previous_rsi: float | None = None
        self.max_price: float | None = None
        self.max_rsi: float | None = None
        self.min_price: float | None = None
        self.min_rsi: float | None = None

    def update(self, *, close: float, rsi: float) -> SignalSide:
        """Return 1 for bullish, -1 for bearish, or 0 for no divergence."""
        self._rsi_window.append(rsi)
        current_is_highest = rsi >= max(self._rsi_window)
        current_is_lowest = rsi <= min(self._rsi_window)

        if current_is_highest or self.max_price is None or self.max_rsi is None:
            self.max_price = close
            self.max_rsi = rsi
        else:
            self.max_price = max(self.max_price, close)
            self.max_rsi = max(self.max_rsi, rsi)

        if current_is_lowest or self.min_price is None or self.min_rsi is None:
            self.min_price = close
            self.min_rsi = rsi
        else:
            self.min_price = min(self.min_price, close)
            self.min_rsi = min(self.min_rsi, rsi)

        signal: SignalSide = 0
        if self._previous_rsi is not None and len(self._max_prices) == 2:
            bearish = (
                self._max_prices[-1] > self._max_prices[-2]
                and self._previous_rsi < self.max_rsi
                and rsi <= self._previous_rsi
            )
            bullish = (
                self._min_prices[-1] < self._min_prices[-2]
                and self._previous_rsi > self.min_rsi
                and rsi >= self._previous_rsi
            )
            # The source gives a bullish signal priority when both conditions occur.
            if bullish:
                signal = 1
            elif bearish:
                signal = -1

        self._max_prices.append(self.max_price)
        self._min_prices.append(self.min_price)
        self._previous_rsi = rsi
        return signal

    def reset(self) -> None:
        self._rsi_window.clear()
        self._max_prices.clear()
        self._min_prices.clear()
        self._previous_rsi = None
        self.max_price = None
        self.max_rsi = None
        self.min_price = None
        self.min_rsi = None


class RelativeStrengthIndexDivergencesLibertusConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 365359."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    overbought: float = 70.0
    oversold: float = 30.0
    hide_pivots: bool = False
    shorter_labels: bool = False
    hide_labels: bool = False
    divergence_lookback: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767


class RelativeStrengthIndexDivergencesLibertus(Strategy):
    """Trade bullish and bearish RSI divergences at bar close.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed
    one-unit ``quantity`` maps to ``order_fraction`` at the benchmark-window median
    BTCUSDT close and venue leverage 10. The source one-order reversal (quantity plus
    open size) is replaced by a reduce-only close first, with the new entry deferred
    until ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending.
    """

    def __init__(self, config: RelativeStrengthIndexDivergencesLibertusConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self.divergence = DivergenceTracker(config.divergence_lookback)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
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
            in_position = False
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if not allow_orders or signal == 0 or self._has_pending():
            return
        current_side = self._current_side()
        if signal == current_side:
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if current_side != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> SignalSide:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        if not self.rsi.initialized:
            return 0
        return self.divergence.update(close=close, rsi=self.rsi.value * 100.0)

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.divergence.reset()
        self._exit_pending = False
        self._deferred_entry = None

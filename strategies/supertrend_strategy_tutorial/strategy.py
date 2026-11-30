"""FMZ SuperTrend tutorial strategy migrated to completed bar events."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isnan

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


STRATEGY_SLUG = "supertrend-strategy-tutorial"


def supertrend_directions(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int,
    factor: float,
) -> list[int]:
    """Return 1 for an upper regime, -1 for a lower regime, and 0 during warm-up."""
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("OHLC input lengths must match")
    if period < 1:
        raise ValueError("period must be positive")
    if not closes:
        return []

    true_ranges = [float("nan")]
    for index in range(1, len(closes)):
        true_ranges.append(
            max(
                highs[index] - lows[index],
                abs(highs[index] - closes[index - 1]),
                abs(lows[index] - closes[index - 1]),
            )
        )

    atr = [float("nan")] * len(closes)
    if len(closes) > period:
        atr[period] = sum(true_ranges[1 : period + 1]) / period
        for index in range(period + 1, len(closes)):
            atr[index] = ((period - 1) * atr[index - 1] + true_ranges[index]) / period

    final_up = [float("nan")] * len(closes)
    final_down = [float("nan")] * len(closes)
    previous_up = 0.0
    previous_down = 0.0
    for index in range(len(closes)):
        if isnan(atr[index]):
            continue
        base_up = (highs[index] + lows[index]) / 2.0 + factor * atr[index]
        base_down = (highs[index] + lows[index]) / 2.0 - factor * atr[index]
        final_up[index] = (
            base_up
            if base_up < previous_up or closes[index - 1] > previous_up
            else previous_up
        )
        final_down[index] = (
            base_down
            if base_down > previous_down or closes[index - 1] < previous_down
            else previous_down
        )
        previous_up = final_up[index]
        previous_down = final_down[index]

    supertrend = [float("nan")] * len(closes)
    previous_trend = float("nan")
    for index in range(period, len(closes)):
        previous_was_up = (
            (isnan(previous_trend) and isnan(final_up[index - 1]))
            or previous_trend == final_up[index - 1]
        )
        previous_was_down = (
            (isnan(previous_trend) and isnan(final_down[index - 1]))
            or previous_trend == final_down[index - 1]
        )
        if previous_was_up:
            current = final_up[index] if closes[index] <= final_up[index] else final_down[index]
        elif previous_was_down:
            current = final_down[index] if closes[index] >= final_down[index] else final_up[index]
        else:
            current = float("nan")
        supertrend[index] = current
        previous_trend = current

    return [
        0 if isnan(value) else (1 if close >= value else -1)
        for close, value in zip(closes, supertrend)
    ]


def regime_transition(directions: list[int]) -> int:
    """Return the latest non-zero regime change, matching the FMZ closed-bar signal."""
    if len(directions) < 2 or directions[-1] == 0 or directions[-1] == directions[-2]:
        return 0
    return directions[-1]


class SuperTrendStrategyTutorialConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 45
    factor: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00075


class SuperTrendStrategyTutorial(Strategy):
    """Trade only on SuperTrend regime changes without immediate position reversal.

    Changelog 2026-09-26 (Strategy Refactor V3): the source fixed ``order_quantity``
    (1 unit) is replaced by the shared managed capital-fraction decision with the
    Runtime exposure snapshot; ``order_fraction`` is calibrated from the HYPEUSDT
    median daily close so the preset keeps the source notional. An opposing regime
    change still only closes reduce-only (no same-signal reversal). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches until
    flat with nothing pending. ``on_stop`` cancels orders and closes reduce-only.
    """

    def __init__(self, config: SuperTrendStrategyTutorialConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=max(500, int(config.period) * 10))
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if len(self._bars) < int(self.config.period) + 2 or self._has_pending():
            return

        bars = list(self._bars)
        directions = supertrend_directions(
            [item.high.as_double() for item in bars],
            [item.low.as_double() for item in bars],
            [item.close.as_double() for item in bars],
            int(self.config.period),
            float(self.config.factor),
        )
        transition = regime_transition(directions)
        close = bar.close.as_double()

        # The FMZ state machine closes an opposing position and waits for a later
        # regime transition instead of reversing on the same signal.
        if transition > 0:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                self._submit_entry(OrderSide.BUY, close)
        elif transition < 0:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short:
                self._submit_entry(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        if self.instrument is None:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._bars.clear()

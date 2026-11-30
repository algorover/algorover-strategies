"""Long-only Octa EMA and Ichimoku strategy migrated from FMZ 434982."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "octa-ema-ichimoku"


def _ema(values: Sequence[float], period: int) -> float:
    """Return a Pine-compatible EMA seeded from the first available value."""
    alpha = 2.0 / (period + 1.0)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def _donchian_midpoint(
    highs: Sequence[float],
    lows: Sequence[float],
    end_index: int,
    period: int,
) -> float:
    """Return the midpoint of the highest high and lowest low in one window."""
    start_index = end_index - period + 1
    return (
        max(highs[start_index : end_index + 1])
        + min(lows[start_index : end_index + 1])
    ) / 2.0


def octa_ema_ichimoku_signal(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    ema_2_period: int,
    ema_8_period: int,
    conversion_period: int,
    base_period: int,
    span_a_period: int,
    displacement: int,
) -> str | None:
    """Return ``ENTER_LONG``, ``EXIT_LONG``, or ``None`` for the latest bar.

    The FMZ source assigns the long cloud midpoint to ``SenkouA`` and assigns
    the displaced average of Tenkan and Kijun to ``SenkouB``. This helper keeps
    those exact formulas even though the labels differ from conventional
    Ichimoku terminology.
    """
    if not closes:
        return None

    ema_2 = _ema(closes, ema_2_period)
    ema_8 = _ema(closes, ema_8_period)
    if ema_2 < ema_8:
        return "EXIT_LONG"
    if ema_2 <= ema_8:
        return None

    current_index = len(closes) - 1
    span_a_index = current_index - displacement
    span_b_index = current_index - base_period
    if (
        span_a_index < span_a_period - 1
        or span_b_index < max(conversion_period, base_period) - 1
    ):
        return None

    span_a = _donchian_midpoint(highs, lows, span_a_index, span_a_period)
    tenkan = _donchian_midpoint(highs, lows, span_b_index, conversion_period)
    kijun = _donchian_midpoint(highs, lows, span_b_index, base_period)
    span_b = (tenkan + kijun) / 2.0
    ribbon_midpoint = (ema_2 + ema_8) / 2.0
    if ribbon_midpoint > span_a and ribbon_midpoint > span_b:
        return "ENTER_LONG"
    return None


class OctaEmaIchimokuStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_1_period: PositiveInt = 5
    ema_2_period: PositiveInt = 11
    ema_3_period: PositiveInt = 15
    ema_4_period: PositiveInt = 18
    ema_5_period: PositiveInt = 21
    ema_6_period: PositiveInt = 24
    ema_7_period: PositiveInt = 28
    ema_8_period: PositiveInt = 34
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    span_a_period: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class OctaEmaIchimokuStrategy(Strategy):
    """Enter long above the displaced cloud and exit on the EMA cross down.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the source fixed 1000 USDT
    cash size maps to ``order_fraction`` 0.1 of the 10000 USDT initial capital. The
    source has no loss exit, so ``stop_loss_pct`` from the actual average fill
    (``avg_px_open``) is checked on every completed signal bar; it cancels open orders
    and closes reduce-only, latching until actually flat with nothing pending. A net
    position without a strategy position record, or an unexpected short, is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: OctaEmaIchimokuStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        # Daily histories stay small, and retaining them preserves Pine's
        # recursively seeded EMA instead of periodically reseeding a window.
        self._bars: deque[Bar] = deque()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return

        signal = octa_ema_ichimoku_signal(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            closes=[item.close.as_double() for item in self._bars],
            ema_2_period=self.config.ema_2_period,
            ema_8_period=self.config.ema_8_period,
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            span_a_period=self.config.span_a_period,
            displacement=self.config.displacement,
        )
        if signal == "ENTER_LONG" and not is_long:
            self._enter_long(bar.close.as_double())
        elif signal == "EXIT_LONG" and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _enter_long(self, price: float) -> None:
        """Submit the long entry sized by the managed capital fraction."""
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

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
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
        self._bars.clear()
        self._exit_pending = False
        self._deferred_entry = None

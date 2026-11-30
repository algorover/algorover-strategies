"""FMZ Ichimoku, Hull MA, and MACD strategy evaluated on daily bars."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt
from typing import Sequence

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


STRATEGY_SLUG = "ichimoku-cloud-quantitative"


@dataclass(frozen=True)
class IndicatorSnapshot:
    """Indicator values consumed by one decision, all for the completed bar."""

    hull: float
    previous_hull: float
    confidence: float
    lead_line_1: float
    lead_line_2: float
    macd: float
    macd_signal: float


def _rounded_period(value: float) -> int:
    """Match PineScript positive-period rounding for the source defaults."""
    return int(value + 0.5)


def _wma(values: Sequence[float], period: int) -> float | None:
    """Return the weighted moving average of the final complete window."""
    if period < 1 or len(values) < period:
        return None
    window = values[-period:]
    denominator = period * (period + 1) / 2.0
    return sum((index + 1) * value for index, value in enumerate(window)) / denominator


def _ema_series(values: Sequence[float], period: int) -> list[float]:
    """Return the Pine-compatible recursive EMA series seeded by its first value."""
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    result = [float(values[0])]
    for value in values[1:]:
        result.append(alpha * value + (1.0 - alpha) * result[-1])
    return result


def _donchian_midpoint(highs: Sequence[float], lows: Sequence[float], period: int) -> float:
    """Return the midpoint of the highest high and lowest low in the final window."""
    return (max(highs[-period:]) + min(lows[-period:])) / 2.0


def indicator_snapshot(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    hull_period: int,
    conversion_period: int,
    base_period: int,
    span_b_period: int,
    macd_signal_period: int,
    macd_fast_period: int,
    macd_slow_period: int,
) -> IndicatorSnapshot | None:
    """Return the source indicators, or ``None`` until every input is warm."""
    if len(highs) != len(lows) or len(highs) != len(closes):
        return None
    required = max(span_b_period, conversion_period, base_period, hull_period + _rounded_period(sqrt(hull_period)))
    if len(closes) < required:
        return None

    half_period = _rounded_period(hull_period / 2.0)
    root_period = _rounded_period(sqrt(hull_period))
    differences: list[float] = []
    for end in range(hull_period, len(closes) + 1):
        window = closes[:end]
        half_wma = _wma(window, half_period)
        full_wma = _wma(window, hull_period)
        if half_wma is not None and full_wma is not None:
            differences.append(2.0 * half_wma - full_wma)
    hull_values = [
        _wma(differences[:end], root_period)
        for end in range(root_period, len(differences) + 1)
    ]
    if len(hull_values) < 2 or hull_values[-1] is None or hull_values[-2] is None:
        return None

    conversion = _donchian_midpoint(highs, lows, conversion_period)
    base = _donchian_midpoint(highs, lows, base_period)
    lead_line_1 = (conversion + base) / 2.0
    lead_line_2 = _donchian_midpoint(highs, lows, span_b_period)

    fast_ema = _ema_series(closes, macd_fast_period)
    slow_ema = _ema_series(closes, macd_slow_period)
    macd_series = [fast - slow for fast, slow in zip(fast_ema, slow_ema)]
    signal_series = _ema_series(macd_series, macd_signal_period)

    return IndicatorSnapshot(
        hull=float(hull_values[-1]),
        previous_hull=float(hull_values[-2]),
        confidence=(closes[-1] - closes[-2]) / closes[-2],
        lead_line_1=lead_line_1,
        lead_line_2=lead_line_2,
        macd=macd_series[-1],
        macd_signal=signal_series[-1],
    )


def decide_action(
    *,
    snapshot: IndicatorSnapshot,
    bar_open: float,
    bar_close: float,
    decision_threshold: float,
    position_side: str | None,
    open_profit_usd: float,
    stop_loss_usd: float,
    take_profit_usd: float,
) -> str | None:
    """Return ``ENTER_LONG``, ``ENTER_SHORT``, a matching close, or ``None``."""
    close_long = (
        snapshot.hull < snapshot.previous_hull
        and bar_close < snapshot.previous_hull
        and snapshot.confidence < decision_threshold
    ) or open_profit_usd < stop_loss_usd or open_profit_usd > take_profit_usd
    if position_side == "LONG" and close_long:
        return "CLOSE_LONG"

    close_short = (
        snapshot.hull > snapshot.previous_hull
        and bar_close > snapshot.previous_hull
        and snapshot.confidence > decision_threshold
    ) or open_profit_usd < stop_loss_usd or open_profit_usd > take_profit_usd
    if position_side == "SHORT" and close_short:
        return "CLOSE_SHORT"
    if position_side is not None:
        return None

    if (
        snapshot.hull > snapshot.previous_hull
        and snapshot.confidence > decision_threshold
        and bar_close > snapshot.previous_hull
        and snapshot.lead_line_1 > snapshot.lead_line_2
        and bar_open < bar_close
        and snapshot.macd > snapshot.macd_signal
    ):
        return "ENTER_LONG"
    if (
        snapshot.hull < snapshot.previous_hull
        and snapshot.confidence < decision_threshold
        and bar_close < snapshot.previous_hull
        and snapshot.lead_line_1 < snapshot.lead_line_2
        and bar_open > bar_close
        and snapshot.macd < snapshot.macd_signal
    ):
        return "ENTER_SHORT"
    return None


class IchimokuCloudQuantitativeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving all numeric FMZ signal defaults.

    ``stop_loss_usd`` is the source dollar loss threshold expressed as a positive
    magnitude: the position closes when its open PnL at the bar close is below
    ``-stop_loss_usd``.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 14
    decision_threshold: float = 0.001
    stop_loss_usd: PositiveFloat = 500.0
    take_profit_usd: PositiveFloat = 25000.0
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    span_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class IchimokuCloudQuantitativeStrategy(Strategy):
    """Trade the FMZ rules once per completed daily bar without pyramiding.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (current equity, gross position, reserved opening
    orders). Entries happen only when flat with no pending orders; there is no
    same-bar reversal. Every close (signal, dollar stop-loss, dollar take-profit) is
    reduce-only from the actual position and latches (cancel open orders, keep
    closing) until actually flat with nothing pending. After a restart without a
    recorded entry fill, the dollar stop is rebuilt from the cache position
    ``avg_px_open`` and quantity; a net position without a strategy position record
    is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (order_notional ->
    order_fraction), positive stop_loss_usd magnitude, exit latch, restart stop rebuild.
    """

    def __init__(self, config: IchimokuCloudQuantitativeStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_usd < 1.0:
            raise ValueError("stop_loss_usd must be at least 1")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=max(720, config.span_b_period + 2))
        self._last_price: float | None = None
        self._entry_price: float | None = None
        self._entry_quantity = 0.0
        self._entry_side: OrderSide | None = None
        self._exit_pending = False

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
        self._last_price = bar.close.as_double()
        position_side = self._position_side()
        if self._exit_pending:
            if self._latch_exit(position_side is not None):
                return
            position_side = None
        if self._has_active_orders():
            return
        reference = self._entry_reference() if position_side is not None else None
        if position_side is not None and reference is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return

        snapshot = indicator_snapshot(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            closes=[item.close.as_double() for item in self._bars],
            hull_period=self.config.hull_period,
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            span_b_period=self.config.span_b_period,
            macd_signal_period=self.config.macd_signal_period,
            macd_fast_period=self.config.macd_fast_period,
            macd_slow_period=self.config.macd_slow_period,
        )
        if snapshot is None:
            return

        action = decide_action(
            snapshot=snapshot,
            bar_open=bar.open.as_double(),
            bar_close=self._last_price,
            decision_threshold=self.config.decision_threshold,
            position_side=position_side,
            open_profit_usd=self._open_profit_usd(position_side, reference),
            stop_loss_usd=-float(self.config.stop_loss_usd),
            take_profit_usd=self.config.take_profit_usd,
        )
        if action in {"CLOSE_LONG", "CLOSE_SHORT"}:
            self._latch_exit(True)
        elif action == "ENTER_LONG":
            self._enter(OrderSide.BUY)
        elif action == "ENTER_SHORT":
            self._enter(OrderSide.SELL)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_active_orders():
            return True
        self._exit_pending = False
        return False

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        self._entry_price = None
        self._entry_quantity = 0.0
        self._entry_side = None
        return None

    def _entry_reference(self) -> tuple[float, float] | None:
        """Return the recorded entry fill, or rebuild it from the cache position."""
        if self._entry_price is not None and self._entry_quantity > 0.0:
            return self._entry_price, self._entry_quantity
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        quantity = float(positions[0].quantity)
        if entry <= 0.0 or quantity <= 0.0:
            return None
        return entry, quantity

    def _open_profit_usd(
        self, position_side: str | None, reference: tuple[float, float] | None,
    ) -> float:
        if position_side is None or reference is None or self._last_price is None:
            return 0.0
        entry_price, entry_quantity = reference
        direction = 1.0 if position_side == "LONG" else -1.0
        multiplier = float(self.instrument.multiplier) if self.instrument is not None else 1.0
        return direction * (self._last_price - entry_price) * entry_quantity * multiplier

    def _enter(self, side: OrderSide) -> None:
        if self.instrument is None or self._last_price is None:
            return
        quantity = self._qty(self._last_price)
        if quantity is None:
            return
        self._entry_side = side
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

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

    def on_order_filled(self, event) -> None:
        """Capture the actual entry fill used by the source dollar PnL exits."""
        if self._entry_side is None or event.order_side != self._entry_side:
            return
        fill_quantity = event.last_qty.as_double()
        fill_price = event.last_px.as_double()
        total_quantity = self._entry_quantity + fill_quantity
        if total_quantity <= 0.0:
            return
        previous_value = (self._entry_price or 0.0) * self._entry_quantity
        self._entry_price = (previous_value + fill_price * fill_quantity) / total_quantity
        self._entry_quantity = total_quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._last_price = None
        self._entry_price = None
        self._entry_quantity = 0.0
        self._entry_side = None
        self._exit_pending = False

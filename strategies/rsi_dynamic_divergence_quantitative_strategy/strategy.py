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


STRATEGY_SLUG = "rsi-dynamic-divergence-quantitative-strategy"


def percent_stop_breached(
    *, is_long: bool, average_entry: float, high: float, low: float, stop_loss_pct: float,
) -> bool:
    """Return whether a completed bar traded stop_loss_pct against the average fill."""
    if is_long:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)


@dataclass(frozen=True)
class DivergenceSignal:
    """Return structure for one confirmed RSI pivot evaluation."""

    bullish: bool
    bearish: bool


class WilderRsi:
    """Incrementally reproduce Pine RSI with Wilder moving averages."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("RSI period must be positive")
        self.period = period
        self.reset()

    def reset(self) -> None:
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            return 100.0
        if self.average_gain == 0.0:
            return 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))


class WilderAtr:
    """Incrementally reproduce Pine ATR with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.reset()

    def reset(self) -> None:
        self.previous_close: float | None = None
        self.seed_ranges: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close

        if self.value is None:
            self.seed_ranges.append(true_range)
            if len(self.seed_ranges) < self.period:
                return None
            self.value = sum(self.seed_ranges) / self.period
        else:
            self.value = (self.value * (self.period - 1) + true_range) / self.period
        return self.value


class RsiPivotDivergenceTracker:
    """Confirm delayed RSI pivots and compare them with the previous pivot."""

    def __init__(
        self,
        look_left: int,
        look_right: int,
        range_lower: int,
        range_upper: int,
    ) -> None:
        if min(look_left, look_right, range_lower) < 1:
            raise ValueError("Pivot parameters must be positive")
        if range_upper < range_lower:
            raise ValueError("Maximum pivot range must not be below minimum range")
        self.look_left = look_left
        self.look_right = look_right
        self.range_lower = range_lower
        self.range_upper = range_upper
        self.window_size = look_left + look_right + 1
        self.reset()

    def reset(self) -> None:
        # Each tuple contains bar index, RSI, low, and high in that order.
        self.window: deque[tuple[int, float, float, float]] = deque(
            maxlen=self.window_size
        )
        self.bar_index = -1
        self.previous_low_pivot: tuple[int, float, float] | None = None
        self.previous_high_pivot: tuple[int, float, float] | None = None

    def update(
        self,
        rsi: float | None,
        low: float,
        high: float,
    ) -> DivergenceSignal:
        self.bar_index += 1
        if rsi is None:
            return DivergenceSignal(False, False)

        self.window.append((self.bar_index, rsi, low, high))
        if len(self.window) < self.window_size:
            return DivergenceSignal(False, False)

        values = list(self.window)
        candidate_index, candidate_rsi, candidate_low, candidate_high = values[
            self.look_left
        ]
        left_rsi = [item[1] for item in values[: self.look_left]]
        right_rsi = [item[1] for item in values[self.look_left + 1 :]]
        pivot_low = candidate_rsi < min(left_rsi) and candidate_rsi <= min(right_rsi)
        pivot_high = candidate_rsi > max(left_rsi) and candidate_rsi >= max(right_rsi)
        bullish = False
        bearish = False

        if pivot_low:
            if self.previous_low_pivot is not None:
                previous_index, previous_rsi, previous_price = self.previous_low_pivot
                bars_since_previous = candidate_index - previous_index - 1
                bullish = (
                    self.range_lower <= bars_since_previous <= self.range_upper
                    and candidate_low < previous_price
                    and candidate_rsi > previous_rsi
                )
            self.previous_low_pivot = (candidate_index, candidate_rsi, candidate_low)

        if pivot_high:
            if self.previous_high_pivot is not None:
                previous_index, previous_rsi, previous_price = self.previous_high_pivot
                bars_since_previous = candidate_index - previous_index - 1
                bearish = (
                    self.range_lower <= bars_since_previous <= self.range_upper
                    and candidate_high > previous_price
                    and candidate_rsi < previous_rsi
                )
            self.previous_high_pivot = (candidate_index, candidate_rsi, candidate_high)

        return DivergenceSignal(bullish, bearish)


def calculate_exit_prices(
    side: OrderSide,
    entry_price: float,
    method: str,
    swing_low: float,
    swing_high: float,
    swing_margin_pct: float,
    rr_swing: float,
    atr_value: float,
    atr_multiplier: float,
    rr_atr: float,
) -> tuple[float, float]:
    """Return the source stop and target as a ``(stop, target)`` tuple."""
    if entry_price <= 0.0:
        raise ValueError("Entry price must be positive")
    if method not in {"Swing", "ATR"}:
        raise ValueError("SL/TP method must be Swing or ATR")

    if side == OrderSide.BUY:
        stop = (
            swing_low * (1.0 - swing_margin_pct / 100.0)
            if method == "Swing"
            else entry_price - atr_value * atr_multiplier
        )
        reward_ratio = rr_swing if method == "Swing" else rr_atr
        return stop, entry_price + (entry_price - stop) * reward_ratio

    stop = (
        swing_high * (1.0 + swing_margin_pct / 100.0)
        if method == "Swing"
        else entry_price + atr_value * atr_multiplier
    )
    reward_ratio = rr_swing if method == "Swing" else rr_atr
    return stop, entry_price - (stop - entry_price) * reward_ratio


class RsiDynamicDivergenceQuantitativeStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable defaults of FMZ 492007."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    look_left: PositiveInt = 5
    look_right: PositiveInt = 5
    range_lower: PositiveInt = 5
    range_upper: PositiveInt = 60
    sl_tp_method: str = "Swing"
    swing_lookback: PositiveInt = 20
    swing_margin_pct: float = 1.0
    rr_swing: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    rr_atr: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 100
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RsiDynamicDivergenceQuantitativeStrategy(Strategy):
    """Trade confirmed regular RSI divergences from FMZ strategy 492007.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the
    account-balance ``allocation_pct``; reversals close reduce-only first and open
    only once flat; an added ``stop_loss_pct`` from the average fill (also covering
    a restarted position) latches reduce-only closes; shutdown closes reduce-only.
    """

    def __init__(
        self,
        config: RsiDynamicDivergenceQuantitativeStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.range_upper < config.range_lower:
            raise ValueError("Maximum pivot range must not be below minimum range")
        if config.sl_tp_method not in {"Swing", "ATR"}:
            raise ValueError("SL/TP method must be Swing or ATR")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be >= 0.01")
        if not 0.0 <= config.swing_margin_pct < 100.0:
            raise ValueError("swing_margin_pct must be in [0, 100)")
        self.instrument: Instrument | None = None
        self.rsi = WilderRsi(config.rsi_length)
        self.atr = WilderAtr(config.atr_length)
        self.divergence = RsiPivotDivergenceTracker(
            config.look_left,
            config.look_right,
            config.range_lower,
            config.range_upper,
        )
        self.recent_lows: deque[float] = deque(maxlen=config.swing_lookback)
        self.recent_highs: deque[float] = deque(maxlen=config.swing_lookback)
        self.entry_price = 0.0
        self.active_stop = 0.0
        self.active_target = 0.0
        self.entry_order_ids: set = set()
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # The added percent stop and its latch run before the source exits.
        latched = self._risk_guard(bar)
        if not latched:
            # Previously calculated exits become active on the following source bar.
            self._check_completed_bar_exits(bar)
        signal = self._update_indicators(bar)
        if not latched:
            if signal.bullish:
                self._reverse_or_enter(OrderSide.BUY, bar.close.as_double())
            elif signal.bearish:
                self._reverse_or_enter(OrderSide.SELL, bar.close.as_double())

        self._update_exit_levels()

    def _risk_guard(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill; True while the exit latch is active."""
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending:
            return self._latch_exit(is_long or is_short)
        if not (is_long or is_short):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        if not positions or percent_stop_breached(
            is_long=is_long,
            average_entry=float(positions[0].avg_px_open),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        ):
            return self._latch_exit(True)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_indicators(self, bar: Bar) -> DivergenceSignal:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.recent_highs.append(high)
        self.recent_lows.append(low)
        rsi_value = self.rsi.update(close)
        self.atr.update(high, low, close)
        return self.divergence.update(rsi_value, low, high)

    def _reverse_or_enter(self, side: OrderSide, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_in_direction = is_long if side == OrderSide.BUY else is_short
        if already_in_direction or self._has_pending_orders():
            return
        if is_long or is_short:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _update_exit_levels(self) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not (is_long or is_short) or self.entry_price <= 0.0:
            return
        if len(self.recent_lows) < self.config.swing_lookback or self.atr.value is None:
            return
        side = OrderSide.BUY if is_long else OrderSide.SELL
        self.active_stop, self.active_target = calculate_exit_prices(
            side,
            self.entry_price,
            self.config.sl_tp_method,
            min(self.recent_lows),
            max(self.recent_highs),
            self.config.swing_margin_pct,
            self.config.rr_swing,
            self.atr.value,
            self.config.atr_multiplier,
            self.config.rr_atr,
        )

    def _check_completed_bar_exits(self, bar: Bar) -> None:
        if self.active_stop <= 0.0 or self.active_target <= 0.0:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        exit_hit = (
            is_long and (low <= self.active_stop or high >= self.active_target)
        ) or (
            is_short and (high >= self.active_stop or low <= self.active_target)
        )
        if exit_hit and not self._has_pending_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_order_filled(self, event) -> None:
        if event.client_order_id not in self.entry_order_ids:
            return
        self.entry_order_ids.discard(event.client_order_id)
        self.entry_price = event.last_px.as_double()

    def on_position_closed(self, event) -> None:
        self.entry_price = 0.0
        self.active_stop = 0.0
        self.active_target = 0.0
        self.entry_order_ids.clear()
        pending = self._pending_reversal
        self._pending_reversal = None
        if pending is None or self._exit_pending:
            return
        instrument_id = self.config.instrument_id
        if (
            self.portfolio.is_net_long(instrument_id)
            or self.portfolio.is_net_short(instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._submit_entry(*pending)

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = None
        self.rsi.reset()
        self.atr.reset()
        self.divergence.reset()
        self.recent_lows.clear()
        self.recent_highs.clear()
        self.entry_price = 0.0
        self.active_stop = 0.0
        self.active_target = 0.0

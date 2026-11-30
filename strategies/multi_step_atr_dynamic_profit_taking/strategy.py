from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-step-atr-dynamic-profit-taking"
MIN_STOP_LOSS_PCT = 0.1


@dataclass(frozen=True)
class AdaptiveAtrSignal:
    """Return structure for one closed bar of the translated Pine calculations."""

    direction: int
    confirmed: bool
    take_profit_atr: float | None


def _mean(values: deque[float]) -> float:
    return sum(values) / len(values)


def _population_stdev(values: list[float]) -> float:
    """Return Pine's default biased standard deviation for a complete window."""
    average = sum(values) / len(values)
    return sqrt(sum((value - average) ** 2 for value in values) / len(values))


def trend_direction(
    *,
    short_ma: float,
    long_ma: float,
    trend_strength: float,
    threshold: float,
) -> int:
    """Return 1, -1, or 0 using the source trend direction rules."""
    if short_ma > long_ma and trend_strength > threshold:
        return 1
    if short_ma < long_ma and trend_strength < -threshold:
        return -1
    return 0


def take_profit_prices(
    *,
    is_long: bool,
    entry_price: float,
    atr: float,
    atr_multipliers: tuple[float, float, float, float],
    fixed_percentages: tuple[float, float, float],
) -> tuple[float, ...]:
    """Return the four ATR and three fixed-percentage take-profit prices."""
    direction = 1.0 if is_long else -1.0
    atr_prices = tuple(entry_price + direction * multiplier * atr for multiplier in atr_multipliers)
    fixed_prices = tuple(
        entry_price * (1.0 + direction * percentage / 100.0)
        for percentage in fixed_percentages
    )
    return atr_prices + fixed_prices


class AdaptiveAtrSignalState:
    """Maintain the source series state without relying on indicator extensions."""

    def __init__(
        self,
        *,
        short_period: int,
        long_period: int,
        momentum_period: int,
        atr_sma_period: int,
        atr_length_tp: int,
        trend_strength_threshold: float,
    ) -> None:
        self.short_period = short_period
        self.long_period = long_period
        self.momentum_period = momentum_period
        self.atr_sma_period = atr_sma_period
        self.atr_length_tp = atr_length_tp
        self.trend_strength_threshold = trend_strength_threshold
        self._closes: deque[float] = deque(maxlen=max(long_period, momentum_period + 1))
        self._true_ranges: deque[float] = deque(maxlen=max(short_period, long_period))
        self._trend_multiples: deque[float] = deque(maxlen=momentum_period)
        self._adaptive_atrs: deque[float] = deque(maxlen=atr_sma_period)
        self._previous_close: float | None = None
        self._tp_seed: list[float] = []
        self._tp_atr: float | None = None

    def update(self, *, high: float, low: float, close: float) -> AdaptiveAtrSignal:
        """Update all source series and return the current closed-bar signal."""
        tp_true_range = high - low
        if self._previous_close is not None:
            tp_true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            self._true_ranges.append(tp_true_range)
        self._update_wilder_atr(tp_true_range)
        self._closes.append(close)
        self._previous_close = close

        adaptive_atr = self._adaptive_atr()
        if adaptive_atr is None:
            return AdaptiveAtrSignal(0, False, self._tp_atr)

        momentum = close - self._closes[0]
        atr_multiple = momentum / adaptive_atr if adaptive_atr != 0.0 else 0.0
        self._trend_multiples.append(atr_multiple)
        self._adaptive_atrs.append(adaptive_atr)
        if (
            len(self._trend_multiples) < self.momentum_period
            or len(self._adaptive_atrs) < self.atr_sma_period
        ):
            return AdaptiveAtrSignal(0, False, self._tp_atr)

        short_ma = sum(list(self._closes)[-self.short_period :]) / self.short_period
        long_ma = sum(list(self._closes)[-self.long_period :]) / self.long_period
        direction = trend_direction(
            short_ma=short_ma,
            long_ma=long_ma,
            trend_strength=_mean(self._trend_multiples),
            threshold=self.trend_strength_threshold,
        )
        confirmed = (
            direction == 1 and close > short_ma and adaptive_atr > _mean(self._adaptive_atrs)
        ) or (
            direction == -1 and close < short_ma and adaptive_atr > _mean(self._adaptive_atrs)
        )
        return AdaptiveAtrSignal(direction, confirmed, self._tp_atr)

    def _adaptive_atr(self) -> float | None:
        if (
            len(self._closes) < self.momentum_period + 1
            or len(self._true_ranges) < self.long_period
        ):
            return None
        closes = list(self._closes)
        stdev = _population_stdev(closes[-self.momentum_period :])
        momentum = closes[-1] - closes[-1 - self.momentum_period]
        momentum_factor = abs(momentum / stdev) if stdev != 0.0 else 0.0
        short_atr = sum(list(self._true_ranges)[-self.short_period :]) / self.short_period
        long_atr = sum(list(self._true_ranges)[-self.long_period :]) / self.long_period
        return (short_atr * momentum_factor + long_atr) / (1.0 + momentum_factor)

    def _update_wilder_atr(self, true_range: float) -> None:
        if self._tp_atr is None:
            self._tp_seed.append(true_range)
            if len(self._tp_seed) == self.atr_length_tp:
                self._tp_atr = sum(self._tp_seed) / self.atr_length_tp
            return
        self._tp_atr = (
            self._tp_atr * (self.atr_length_tp - 1) + true_range
        ) / self.atr_length_tp

    def reset(self) -> None:
        """Clear all rolling series so the instance can be reused safely."""
        self._closes.clear()
        self._true_ranges.clear()
        self._trend_multiples.clear()
        self._adaptive_atrs.clear()
        self._previous_close = None
        self._tp_seed.clear()
        self._tp_atr = None


class MultiStepAtrDynamicProfitTakingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 474064."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 3
    long_period: PositiveInt = 7
    momentum_period: PositiveInt = 7
    atr_sma_period: PositiveInt = 7
    trend_strength_threshold: PositiveFloat = 1.618
    atr_length_tp: PositiveInt = 14
    atr_multiplier_tp1: PositiveFloat = 2.618
    atr_multiplier_tp2: PositiveFloat = 5.0
    atr_multiplier_tp3: PositiveFloat = 10.0
    atr_multiplier_tp4: PositiveFloat = 13.82
    tp_level_percent1: PositiveFloat = 3.0
    tp_level_percent2: PositiveFloat = 8.0
    tp_level_percent3: PositiveFloat = 17.0
    tp_percent_atr: PositiveFloat = 10.0
    tp_percent_fixed: PositiveFloat = 10.0
    use_multi_step_tp: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MultiStepAtrDynamicProfitTaking(Strategy):
    """Trade confirmed adaptive-ATR trends with seven partial profit targets.

    Managed runtime contract: the source 10%-of-equity entry maps to a capital
    fraction of initial capital sized by the shared capital-fraction decision
    against the Runtime exposure snapshot. Partial take-profits are reduce-only
    limit orders. A confirmed opposite signal cancels them, closes the position
    reduce-only first and opens the new side only after ``on_position_closed``
    proves the account flat with no pending orders. The source defines no loss
    exit; a percent stop from the actual average entry (``stop_loss_pct``) is
    checked on completed bars and latches: cancel open orders and keep closing
    reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MultiStepAtrDynamicProfitTakingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_state = AdaptiveAtrSignalState(
            short_period=config.short_period,
            long_period=config.long_period,
            momentum_period=config.momentum_period,
            atr_sma_period=config.atr_sma_period,
            atr_length_tp=config.atr_length_tp,
            trend_strength_threshold=float(config.trend_strength_threshold),
        )
        self._entry_order = None
        self._take_profit_orders: list[tuple[int, object]] = []
        self._filled_take_profit_levels: set[int] = set()
        self._latest_tp_atr: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=trade_id)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            self._take_profit_orders.clear()
            self._filled_take_profit_levels.clear()
            if self._latch_exit(in_position):
                return
            in_position = False
        if not in_position:
            self._take_profit_orders.clear()
            self._filled_take_profit_levels.clear()
            if self._has_pending() or not signal.confirmed:
                return
            side = OrderSide.BUY if signal.direction == 1 else OrderSide.SELL
            self._enter(side, bar.close.as_double())
            return

        opposite = signal.confirmed and (
            (is_long and signal.direction == -1) or (is_short and signal.direction == 1)
        )
        if opposite:
            side = OrderSide.SELL if is_long else OrderSide.BUY
            # Cancel the partial take-profits, close first, open only when flat.
            self.cancel_all_orders(trade_id)
            self._take_profit_orders.clear()
            self._filled_take_profit_levels.clear()
            self._stage(side, bar.close.as_double(), opposite_open=True)
            return
        if positions:
            self._sync_take_profit_orders(positions[0])

    def on_order_filled(self, event) -> None:
        """Install exits as soon as an entry fill becomes visible in the cache."""
        self._filled_take_profit_levels.update(
            level
            for level, order in self._take_profit_orders
            if event.client_order_id == order.client_order_id
        )
        self._take_profit_orders = [
            (level, order)
            for level, order in self._take_profit_orders
            if event.client_order_id != order.client_order_id
        ]
        if self._entry_order is None or event.client_order_id != self._entry_order.client_order_id:
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            self._sync_take_profit_orders(positions[0])

    def _update_signal(self, bar: Bar) -> AdaptiveAtrSignal:
        signal = self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self._latest_tp_atr = signal.take_profit_atr
        return signal

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._entry_order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(self._entry_order)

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

    def _sync_take_profit_orders(self, position) -> None:
        if not self.config.use_multi_step_tp or self._latest_tp_atr is None:
            return
        prices = take_profit_prices(
            is_long=position.is_long,
            entry_price=float(position.avg_px_open),
            atr=self._latest_tp_atr,
            atr_multipliers=(
                float(self.config.atr_multiplier_tp1),
                float(self.config.atr_multiplier_tp2),
                float(self.config.atr_multiplier_tp3),
                float(self.config.atr_multiplier_tp4),
            ),
            fixed_percentages=(
                float(self.config.tp_level_percent1),
                float(self.config.tp_level_percent2),
                float(self.config.tp_level_percent3),
            ),
        )
        if self._take_profit_orders:
            for level, order in self._take_profit_orders:
                self.modify_order(order, price=self.instrument.make_price(prices[level]))
            return
        self._create_take_profit_orders(position, prices)

    def _create_take_profit_orders(self, position, prices: tuple[float, ...]) -> None:
        assert self.instrument is not None
        percentages = (float(self.config.tp_percent_atr),) * 4 + (
            float(self.config.tp_percent_fixed),
        ) * 3
        side = OrderSide.SELL if position.is_long else OrderSide.BUY
        position_quantity = position.quantity.as_double()
        for level, (price, percentage) in enumerate(zip(prices, percentages, strict=True)):
            if level in self._filled_take_profit_levels:
                continue
            try:
                quantity = self.instrument.make_qty(
                    position_quantity * percentage / 100.0,
                    round_down=True,
                )
            except ValueError:
                continue
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=self.instrument.make_price(price),
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
            self._take_profit_orders.append((level, order))
            self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_state.reset()
        self._entry_order = None
        self._take_profit_orders.clear()
        self._filled_take_profit_levels.clear()
        self._latest_tp_atr = None

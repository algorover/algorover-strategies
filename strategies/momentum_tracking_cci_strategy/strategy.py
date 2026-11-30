from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from statistics import fmean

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


STRATEGY_SLUG = "momentum-tracking-cci-strategy"

def calculate_cci(values: tuple[float, ...] | list[float]) -> float | None:
    """Return Pine-compatible CCI for one complete HLC3 window."""

    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


def crossed_over(previous: float | None, current: float, level: float) -> bool:
    """Match Pine crossover semantics for a fixed level."""

    return previous is not None and previous <= level and current > level


def crossed_under(previous: float | None, current: float, level: float) -> bool:
    """Match Pine crossunder semantics for a fixed level."""

    return previous is not None and previous >= level and current < level


def entry_side(
    previous_cci: float | None,
    current_cci: float,
    oversold: float,
    overbought: float,
    use_ema: bool,
    close_price: float,
    ema: float,
) -> OrderSide | None:
    """Return the source entry side, with long evaluated before short."""

    if crossed_over(previous_cci, current_cci, oversold) and (
        not use_ema or close_price > ema
    ):
        return OrderSide.BUY
    if crossed_under(previous_cci, current_cci, overbought) and (
        not use_ema or close_price < ema
    ):
        return OrderSide.SELL
    return None


@dataclass(frozen=True)
class ExitLevels:
    """Price exits returned as ``(long_tp, long_sl, short_tp, short_sl)``."""

    long_tp: float | None
    long_sl: float | None
    short_tp: float | None
    short_sl: float | None


def calculate_exit_levels(
    entry_price: float,
    atr: float | None,
    use_percentage_exits: bool,
    use_atr_exits: bool,
    take_profit_pct: float,
    stop_loss_pct: float,
    atr_multiplier: float,
    risk_reward_ratio: float,
) -> ExitLevels:
    """Return price exits using the source method selection and precedence."""

    levels = ExitLevels(None, None, None, None)
    if use_percentage_exits:
        levels = ExitLevels(
            long_tp=entry_price * (1.0 + take_profit_pct / 100.0),
            long_sl=entry_price * (1.0 - stop_loss_pct / 100.0),
            short_tp=entry_price * (1.0 - take_profit_pct / 100.0),
            short_sl=entry_price * (1.0 + stop_loss_pct / 100.0),
        )
    if use_atr_exits:
        if atr is None:
            return ExitLevels(None, None, None, None)
        long_sl = entry_price - atr * atr_multiplier
        short_sl = entry_price + atr * atr_multiplier
        # The unusual short target intentionally preserves the FMZ formula.
        levels = ExitLevels(
            long_tp=((entry_price - long_sl) * risk_reward_ratio) + entry_price,
            long_sl=long_sl,
            short_tp=((entry_price - short_sl) * risk_reward_ratio) - entry_price,
            short_sl=short_sl,
        )
    return levels


def price_exit_hit(
    is_long: bool,
    high_price: float,
    low_price: float,
    levels: ExitLevels,
) -> bool:
    """Return whether an OHLC bar touches either active source price exit."""

    tolerance = max(abs(high_price), abs(low_price), 1.0) * 1e-12
    if is_long:
        return (
            (levels.long_tp is not None and high_price + tolerance >= levels.long_tp)
            or (levels.long_sl is not None and low_price - tolerance <= levels.long_sl)
        )
    return (
        (levels.short_tp is not None and low_price - tolerance <= levels.short_tp)
        or (levels.short_sl is not None and high_price + tolerance >= levels.short_sl)
    )


class MomentumTrackingCciStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving representable defaults from FMZ 430170."""

    instrument_id: InstrumentId
    bar_type: BarType
    cci_length: PositiveInt = 14
    overbought: float = 150.0
    oversold: float = -140.0
    use_ema: bool = True
    ema_length: PositiveInt = 55
    use_percentage_exits: bool = True
    use_atr_exits: bool = False
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    atr_length: PositiveInt = 20
    atr_multiplier: PositiveFloat = 4.0
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class MomentumTrackingCciStrategy(Strategy):
    """Bidirectional hourly CCI strategy migrated from FMZ 430170.

    Signals use HLC3 CCI crossings and an optional HLC3 EMA direction filter.
    Percentage exits are active by default; ATR exits replace them when enabled.
    Opposite entry signals reverse an existing net position, matching Pine's
    default no-pyramiding reversal lifecycle.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. Reversals close
    reduce-only first and open only after ``on_position_closed`` proves the
    account flat with nothing pending, instead of one double-size order. Price
    and CCI exits (and a position without an average entry) cancel open orders
    and latch reduce-only closes until flat. At least one price-exit method must
    stay enabled so every position keeps a loss exit.
    """

    def __init__(self, config: MomentumTrackingCciStrategyConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be below overbought")
        if not (config.use_percentage_exits or config.use_atr_exits):
            raise ValueError("enable use_percentage_exits or use_atr_exits for a loss exit")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._cci_values: deque[float] = deque(maxlen=config.cci_length)
        self._atr_seed: deque[float] = deque(maxlen=config.atr_length)
        self._previous_cci: float | None = None
        self._ema: float | None = None
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._entry_price = 0.0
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
            value = self._update_indicators(data)
            if value is not None:
                self._previous_cci = value

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        current_cci = self._update_indicators(bar)
        if current_cci is None or self._ema is None:
            return

        close_price = bar.close.as_double()
        signal = entry_side(
            self._previous_cci,
            current_cci,
            self.config.oversold,
            self.config.overbought,
            self.config.use_ema,
            close_price,
            self._ema,
        )
        exit_long_on_cci = crossed_over(
            self._previous_cci,
            current_cci,
            self.config.overbought,
        )
        exit_short_on_cci = crossed_under(
            self._previous_cci,
            current_cci,
            self.config.oversold,
        )
        self._previous_cci = current_cci
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if is_long or is_short:
            entry_price = self._average_entry()
            if entry_price is None:
                self._latch_exit(True)
                return
            levels = calculate_exit_levels(
                entry_price,
                self._atr,
                self.config.use_percentage_exits,
                self.config.use_atr_exits,
                self.config.take_profit_pct,
                self.config.stop_loss_pct,
                self.config.atr_multiplier,
                self.config.risk_reward_ratio,
            )
            price_hit = price_exit_hit(
                is_long,
                bar.high.as_double(),
                bar.low.as_double(),
                levels,
            )
            cci_exit = exit_long_on_cci if is_long else exit_short_on_cci
            opposite = (is_long and signal == OrderSide.SELL) or (
                is_short and signal == OrderSide.BUY
            )
            if opposite:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (signal, close_price)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif price_hit or cci_exit:
                self._entry_price = 0.0
                self._latch_exit(True)
            return

        if signal is not None:
            self._submit_entry(signal, close_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry(side, price)

    def _update_indicators(self, bar: Bar) -> float | None:
        """Advance HLC3 CCI, EMA, and Wilder ATR and return the current CCI."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = (high + low + close) / 3.0
        self._cci_values.append(source)

        alpha = 2.0 / (self.config.ema_length + 1.0)
        self._ema = source if self._ema is None else alpha * source + (1.0 - alpha) * self._ema

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.config.atr_length:
                self._atr = fmean(self._atr_seed)
        else:
            self._atr = (
                self._atr * (self.config.atr_length - 1) + true_range
            ) / self.config.atr_length

        if len(self._cci_values) < self.config.cci_length:
            return None
        return calculate_cci(tuple(self._cci_values))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, reference_price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = reference_price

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._cci_values.clear()
        self._atr_seed.clear()
        self._previous_cci = None
        self._ema = None
        self._atr = None
        self._previous_close = None
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

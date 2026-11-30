from __future__ import annotations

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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-v-pattern-swing"


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossover state for completed values."""
    return previous is not None and current > level and previous <= level


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder state for completed values."""
    return previous is not None and current < level and previous >= level


def update_ema(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-style EMA value, seeded by the first observation."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def rounded_quantity_or_none(instrument: Instrument, raw_quantity: float):
    """Return an executable rounded quantity, or skip a sub-increment residual."""
    try:
        quantity = instrument.make_qty(raw_quantity, round_down=True)
    except ValueError:
        return None
    return quantity if quantity.as_double() > 0.0 else None


def source_entry_signal(
    *,
    short_ema: float,
    long_ema: float,
    prior_lows: tuple[float, ...],
    prior_rsis: tuple[float, ...],
    current_rsi: float,
) -> bool:
    """Evaluate the source long entry from completed bars."""
    if len(prior_lows) < 3 or len(prior_rsis) < 2:
        return False
    return (
        short_ema > long_ema
        and prior_lows[0] < prior_lows[1]
        and prior_lows[0] < prior_lows[2]
        and current_rsi > prior_rsis[0]
        and current_rsi > prior_rsis[1]
        and crossed_above(prior_rsis[0], current_rsi, 30.0)
    )


def source_exit_fraction(
    *,
    previous_rsi: float | None,
    current_rsi: float,
    close: float,
    average_entry_price: float,
    stop_loss_percent: float,
) -> float:
    """Return the fraction closed by all source exit calls on this bar."""
    stop_price = average_entry_price * (1.0 - stop_loss_percent / 100.0)
    if crossed_above(previous_rsi, current_rsi, 70.0):
        stop_price = average_entry_price
    if crossed_below(previous_rsi, current_rsi, 10.0) or close < stop_price:
        return 1.0

    fraction = 0.0
    if crossed_below(previous_rsi, current_rsi, 70.0):
        fraction += 0.5
    if crossed_below(previous_rsi, current_rsi, 90.0):
        fraction += 0.75
    return min(fraction, 1.0)


class RsiVPatternSwingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 5
    stop_loss_percent: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.006531
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00784


class RsiVPatternSwingStrategy(Strategy):
    """Hourly bar-close implementation of FMZ strategy 438481.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size``; exits use the actual position (``avg_px_open``) reduce-only, so the
    source close-based stop is rebuilt after a restart, and full exits latch until flat.
    """

    def __init__(self, config: RsiVPatternSwingStrategyConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.1, 100)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.short_ema: float | None = None
        self.long_ema: float | None = None
        self.prior_lows: list[float] = []
        self.prior_rsis: list[float] = []
        self._exit_pending = False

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
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_rsi = self.prior_rsis[0] if self.prior_rsis else None
        entry_signal, current_rsi = self._update_signal_state(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        if self._exit_pending:
            self._latch_exit(in_position)
            return
        position = self._position()
        if in_position and (not is_long or position is None):
            # Unknown or opposite net position (e.g. after restart): close, never hold it.
            self._latch_exit(in_position)
            return
        if not self.rsi.initialized or self._has_pending():
            return

        if is_long:
            exit_fraction = source_exit_fraction(
                previous_rsi=previous_rsi,
                current_rsi=current_rsi,
                close=bar.close.as_double(),
                average_entry_price=float(position.avg_px_open),
                stop_loss_percent=self.config.stop_loss_percent,
            )
            if exit_fraction >= 1.0:
                self._latch_exit(True)
            elif exit_fraction > 0.0:
                self._reduce(position, exit_fraction)
            return

        if entry_signal:
            self._enter(bar.close.as_double())

    def _update_signal_state(self, bar: Bar) -> tuple[bool, float]:
        """Evaluate against prior bars, then commit the current bar state."""
        close = bar.close.as_double()
        self.short_ema = update_ema(self.short_ema, close, 20)
        self.long_ema = update_ema(self.long_ema, close, 50)
        self.rsi.update_raw(close)

        current_rsi = self.rsi.value * 100.0 if self.rsi.initialized else 0.0
        entry_signal = False
        if self.rsi.initialized:
            entry_signal = source_entry_signal(
                short_ema=self.short_ema,
                long_ema=self.long_ema,
                prior_lows=tuple(self.prior_lows),
                prior_rsis=tuple(self.prior_rsis),
                current_rsi=current_rsi,
            )
            self.prior_rsis.insert(0, current_rsi)
            del self.prior_rsis[2:]

        self.prior_lows.insert(0, bar.low.as_double())
        del self.prior_lows[3:]
        return entry_signal, current_rsi

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reduce(self, position, fraction: float) -> None:
        """Source partial exit: sell the fraction of the actual position, reduce-only."""
        assert self.instrument is not None
        quantity = rounded_quantity_or_none(
            self.instrument, abs(position.quantity.as_double()) * fraction,
        )
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
                tags=["SOURCE_EXIT"],
            ),
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
                tags=["LONG"],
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.short_ema = None
        self.long_ema = None
        self.prior_lows.clear()
        self.prior_rsis.clear()
        self._exit_pending = False

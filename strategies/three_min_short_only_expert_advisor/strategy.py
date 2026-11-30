from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "three-min-short-only-expert-advisor"


class PineEma:
    """Track a Pine-compatible EMA seeded from the first source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Return the updated EMA value."""
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class T3State:
    """Track the source six-stage EMA cascade and T3 coefficients."""

    def __init__(self, period: int, volume_factor: float) -> None:
        self.volume_factor = volume_factor
        self._emas = [PineEma(period) for _ in range(6)]

    def update(self, close: float) -> float:
        """Return the T3 value for one completed bar."""
        values: list[float] = []
        current = close
        for ema in self._emas:
            current = ema.update(current)
            values.append(current)

        factor = self.volume_factor
        c1 = -(factor**3)
        c2 = 3.0 * factor**2 + 3.0 * factor**3
        c3 = -6.0 * factor**2 - 3.0 * factor - 3.0 * factor**3
        c4 = 1.0 + 3.0 * factor + factor**3 + 3.0 * factor**2
        return c1 * values[5] + c2 * values[4] + c3 * values[3] + c4 * values[2]

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


@dataclass(frozen=True)
class CandleValues:
    """Provide the OHLC values needed by the three-bar source pattern."""

    open: float
    high: float
    low: float
    close: float


def is_short_entry(
    oldest: CandleValues,
    previous: CandleValues,
    current: CandleValues,
    t3: float,
) -> bool:
    """Return whether the completed three-bar pattern and sell signal agree."""
    return (
        oldest.close < oldest.open
        and previous.close < previous.open
        and current.close < current.open
        and previous.close <= current.high
        and previous.close > current.close
        and previous.low > current.low
        and oldest.high > previous.high
        and oldest.low <= previous.low
        and current.close > t3
    )


def short_exit_prices(
    entry_price: Decimal,
    price_increment: Decimal,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> tuple[Decimal, Decimal]:
    """Return take-profit and stop-loss prices for a short entry."""
    return (
        entry_price - price_increment * take_profit_ticks,
        entry_price + price_increment * stop_loss_ticks,
    )


class ThreeMinuteShortExpertConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ three-minute short-only expert strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    t3_period: PositiveInt = 150
    t3_volume_factor: PositiveFloat = 0.7
    take_profit_ticks: PositiveInt = 4
    stop_loss_ticks: PositiveInt = 16
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.009
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class ThreeMinuteShortExpert(Strategy):
    """Enter short brackets when the source pattern closes above its T3 line.

    Managed runtime (Strategy Refactor V3): the market short entry is sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot (current
    equity, gross position, reserved opening orders). The legacy fixed 1 SOL size
    maps to ``order_fraction``. The bracket take-profit and stop-loss children are
    reduce-only venue orders. A short position without any open or in-flight
    strategy order (lost bracket after a restart, or a rejected/cancelled child)
    is closed reduce-only through a persistent exit latch until actually flat with
    nothing pending; no entry is taken on that path.
    """

    def __init__(self, config: ThreeMinuteShortExpertConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.t3 = T3State(config.t3_period, float(config.t3_volume_factor))
        self._bars: deque[CandleValues] = deque(maxlen=3)
        self._exit_pending = False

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_signal = self._update(bar)
        instrument_id = self.config.instrument_id
        in_position = not self.portfolio.is_flat(instrument_id)
        if self._exit_pending or (in_position and not self._has_pending()):
            # Unprotected position (bracket missing) or latched exit: close first.
            self._latch_exit(in_position)
            if self._exit_pending:
                return
        if not entry_signal or self._has_active_orders_or_position():
            return
        self._enter_short_bracket(bar)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _update(self, bar: Bar) -> bool:
        """Update T3 and bar history, then return the completed-bar entry signal."""
        close = bar.close.as_double()
        t3 = self.t3.update(close)
        self._bars.append(
            CandleValues(
                open=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=close,
            )
        )
        if len(self._bars) < 3:
            return False
        return is_short_entry(*self._bars, t3)

    def _has_active_orders_or_position(self) -> bool:
        """Prevent pyramiding while an entry, exit, or position is active."""
        return bool(
            not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        )

    def _enter_short_bracket(self, bar: Bar) -> None:
        """Submit the market short with linked reduce-only tick-based exits."""
        assert self.instrument is not None
        quantity = self._quantity(bar.close.as_double())
        if quantity is None:
            return

        entry_price = Decimal(str(bar.close))
        price_increment = Decimal(str(self.instrument.price_increment))
        take_profit, stop_loss = short_exit_prices(
            entry_price,
            price_increment,
            self.config.take_profit_ticks,
            self.config.stop_loss_ticks,
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            time_in_force=TimeInForce.GTC,
            emulation_trigger=TriggerType.NO_TRIGGER,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.t3.reset()
        self._bars.clear()
        self._exit_pending = False

from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "low-lag-triple-moving-average-fast-trading"


MOVING_AVERAGE_TYPES = {
    "nkclose",
    "ema",
    "emadelay",
    "fastema",
    "tema",
    "temadelay",
}


def detect_cross_signal(
    previous_a: float | None,
    previous_c: float | None,
    current_a: float,
    current_b: float,
    current_c: float,
) -> tuple[bool, bool]:
    """Return the Pine cross signal as ``(long_signal, short_signal)``."""
    if previous_a is None or previous_c is None:
        return False, False
    crossed_up = previous_a <= previous_c and current_a > current_c
    crossed_down = previous_a >= previous_c and current_a < current_c
    return crossed_up and current_a > current_b, crossed_down and current_a < current_b


class LowLagTripleMovingAverageFastTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    moving_average_type: str = "temadelay"
    momentum_length: int = 8
    momentum_multiplier: float = 1.2
    take_profit_ticks: int = 200
    stop_loss_ticks: int = 130
    trailing_ticks: int = 1
    warmup_days: int = 21
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class LowLagTripleMovingAverageFastTrading(Strategy):
    """FMZ 436519 low-lag triple moving-average long/short strategy.

    The FMZ function named ``tema`` computes DEMA as ``2 * EMA - EMA(EMA)``.
    Exit distances use instrument ticks, matching Pine profit, loss, and
    trailing-point units. Intrabar threshold checks use completed bar extremes.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The tick take-profit, fixed stop
    and trailing stop are measured from the actual average entry price of the cached
    position (restart-safe); a breach cancels open orders and closes reduce-only
    through a persistent latch until actually flat with nothing pending, with no
    entry on that path. An opposite cross closes reduce-only first and defers the
    new entry until ``on_position_closed`` proves the account flat with no pending
    orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (legacy
    fractional_capital 1.0 mapped to order_fraction 1.0), avg-fill exits, exit latch
    and close-then-open flip.
    """

    def __init__(self, config: LowLagTripleMovingAverageFastTradingConfig) -> None:
        super().__init__(config)
        if config.moving_average_type not in MOVING_AVERAGE_TYPES:
            raise ValueError("moving_average_type is not supported")
        if config.momentum_length <= 0:
            raise ValueError("momentum_length must be positive")
        if config.take_profit_ticks < 0:
            raise ValueError("take_profit_ticks must be non-negative")
        if config.stop_loss_ticks < 1 or config.trailing_ticks < 1:
            raise ValueError("stop_loss_ticks and trailing_ticks must be >= 1")
        if config.warmup_days <= 0:
            raise ValueError("warmup_days must be positive")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._primary = {
            length: ExponentialMovingAverage(length) for length in (12, 26, 55)
        }
        self._secondary = {
            length: ExponentialMovingAverage(length) for length in (12, 26, 55)
        }
        self._closes: deque[float] = deque(maxlen=config.momentum_length + 1)
        self._delayed_a: deque[float] = deque(maxlen=3)
        self._previous_a: float | None = None
        self._previous_c: float | None = None
        self._trailing_extreme: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and self._exit_triggered(bar, is_long=is_long):
            # Source order: an exit bar returns before the signal update.
            self._latch_exit(in_position)
            return

        long_signal, short_signal = self._advance(bar.close.as_double())
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_signal and not short_signal):
            return

        price = bar.close.as_double()
        if long_signal and not is_long:
            self._stage(OrderSide.BUY, price, opposite_open=is_short)
        elif short_signal and not is_short:
            self._stage(OrderSide.SELL, price, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_opened(self, event) -> None:
        """Seed the trailing extreme from the actual fill price."""
        if event.instrument_id != self.config.instrument_id:
            return
        self._trailing_extreme = float(event.avg_px_open)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._trailing_extreme = None
        if self._deferred_entry is None:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, close: float) -> tuple[bool, bool]:
        values = self._moving_average_values(close)
        if values is None:
            return False, False
        current_a, current_b, current_c = values
        signal = detect_cross_signal(
            self._previous_a,
            self._previous_c,
            current_a,
            current_b,
            current_c,
        )
        self._previous_a = current_a
        self._previous_c = current_c
        return signal

    def _moving_average_values(self, close: float) -> tuple[float, float, float] | None:
        transformed = self._transformed_source(close)
        average_type = self.config.moving_average_type
        if average_type in {"nkclose", "fastema"} and transformed is None:
            return None
        source = transformed if average_type in {"nkclose", "fastema"} else close
        assert source is not None

        lengths = (12,) if average_type in {"nkclose", "emadelay", "temadelay"} else (12, 26, 55)
        ema_values: dict[int, float] = {}
        dema_values: dict[int, float] = {}
        for length in lengths:
            primary = self._primary[length]
            secondary = self._secondary[length]
            primary.update_raw(source)
            secondary.update_raw(float(primary.value))
            ema_values[length] = float(primary.value)
            dema_values[length] = 2.0 * float(primary.value) - float(secondary.value)

        if average_type in {"nkclose", "emadelay"}:
            return self._delayed_values(ema_values[12])
        if average_type == "temadelay":
            return self._delayed_values(dema_values[12])
        selected = dema_values if average_type == "tema" else ema_values
        indicators = self._secondary if average_type == "tema" else self._primary
        if not all(indicators[length].initialized for length in (12, 26, 55)):
            return None
        return selected[12], selected[26], selected[55]

    def _transformed_source(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) <= self.config.momentum_length:
            return None
        momentum = close - self._closes[0]
        return close + self.config.momentum_multiplier * momentum

    def _delayed_values(self, value: float) -> tuple[float, float, float] | None:
        self._delayed_a.append(value)
        if len(self._delayed_a) < 3:
            return None
        return self._delayed_a[-1], self._delayed_a[-2], self._delayed_a[-3]

    def _exit_triggered(self, bar: Bar, *, is_long: bool) -> bool:
        """Tick exits from the actual average fill; restart-safe (read from cache)."""
        if self._has_pending():
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        tick = self.instrument.price_increment.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            self._trailing_extreme = max(self._trailing_extreme or high, high)
            profit_hit = self.config.take_profit_ticks > 0 and high >= (
                entry + self.config.take_profit_ticks * tick
            )
            fixed_stop = entry - self.config.stop_loss_ticks * tick
            trailing_stop = self._trailing_extreme - self.config.trailing_ticks * tick
            stop_hit = low <= fixed_stop or low <= trailing_stop
        else:
            self._trailing_extreme = min(self._trailing_extreme or low, low)
            profit_hit = self.config.take_profit_ticks > 0 and low <= (
                entry - self.config.take_profit_ticks * tick
            )
            fixed_stop = entry + self.config.stop_loss_ticks * tick
            trailing_stop = self._trailing_extreme + self.config.trailing_ticks * tick
            stop_hit = high >= fixed_stop or high >= trailing_stop
        return profit_hit or stop_hit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for indicator in (*self._primary.values(), *self._secondary.values()):
            indicator.reset()
        self._closes.clear()
        self._delayed_a.clear()
        self._previous_a = None
        self._previous_c = None
        self._trailing_extreme = None
        self._exit_pending = False
        self._deferred_entry = None

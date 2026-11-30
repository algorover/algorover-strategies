from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "morning-candle-breakout-reversion"


@dataclass(frozen=True)
class MorningCandleDecision:
    """Return one source-ordered bar decision for entry and position closure."""

    entry_direction: str | None = None
    close_position: bool = False


class MorningCandleSignal:
    """Evaluate the FMZ morning-range rules on completed UTC bars."""

    def __init__(
        self,
        morning_hour: int = 11,
        morning_minute: int = 0,
        exit_hour: int = 15,
        exit_minute: int = 15,
    ) -> None:
        if not 0 <= morning_hour <= 23 or not 0 <= exit_hour <= 23:
            raise ValueError("hours must be between 0 and 23")
        if not 0 <= morning_minute <= 59 or not 0 <= exit_minute <= 59:
            raise ValueError("minutes must be between 0 and 59")
        self.morning_hour = morning_hour
        self.morning_minute = morning_minute
        self.exit_hour = exit_hour
        self.exit_minute = exit_minute
        self.morning_high: float | None = None
        self.morning_low: float | None = None
        self.previous_close: float | None = None
        self.trade_direction = 0
        self.no_new_trades = False
        self._last_time: datetime | None = None

    def update(
        self,
        bar_time: datetime,
        high: float,
        low: float,
        close: float,
    ) -> MorningCandleDecision:
        """Consume one ordered bar and return its entry and close instructions."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")

        is_morning_bar = (
            utc_time.hour == self.morning_hour
            and utc_time.minute == self.morning_minute
        )
        if is_morning_bar:
            self.morning_high = high
            self.morning_low = low
            self.no_new_trades = False

        entry_direction: str | None = None
        after_morning = (
            utc_time.hour > self.morning_hour
            or (
                utc_time.hour == self.morning_hour
                and utc_time.minute > self.morning_minute
            )
        )
        levels_ready = self.morning_high is not None and self.morning_low is not None
        if (
            levels_ready
            and after_morning
            and not self.no_new_trades
            and self.previous_close is not None
        ):
            if self.previous_close > self.morning_high and close > self.morning_high:
                if self.trade_direction != 1:
                    entry_direction = "LONG"
                    self.trade_direction = 1
            if self.previous_close < self.morning_low and close < self.morning_low:
                if self.trade_direction != -1:
                    entry_direction = "SHORT"
                    self.trade_direction = -1

        close_position = False
        if levels_ready and self.trade_direction == 1 and low <= self.morning_low:
            close_position = True
            self.trade_direction = 0
        elif levels_ready and self.trade_direction == -1 and high >= self.morning_high:
            close_position = True
            self.trade_direction = 0

        if utc_time.hour == self.exit_hour and utc_time.minute == self.exit_minute:
            close_position = True
            self.trade_direction = 0
            self.no_new_trades = True

        self.previous_close = close
        self._last_time = utc_time
        return MorningCandleDecision(entry_direction, close_position)

    def reset(self) -> None:
        """Clear all source state, including the prior close and session gate."""
        self.morning_high = None
        self.morning_low = None
        self.previous_close = None
        self.trade_direction = 0
        self.no_new_trades = False
        self._last_time = None


class MorningCandleBreakoutReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 458267 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    morning_hour: int = 11
    morning_minute: int = 0
    exit_hour: int = 15
    exit_minute: int = 15
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.6e-05


class MorningCandleBreakoutReversionStrategy(Strategy):
    """Trade two-close breakouts and source-defined range or clock exits.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit quantity that was doubled on a netting reversal). An opposite breakout closes
    reduce-only first and opens the new side only in ``on_position_closed`` once flat with
    nothing pending. ``stop_loss_pct`` adds a loss exit from the actual average entry on
    every completed bar (also after a restart, when the range state is not the position's);
    a net position without a strategy position record is closed. Risk exits latch until flat.
    """

    def __init__(self, config: MorningCandleBreakoutReversionConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = MorningCandleSignal(
            morning_hour=config.morning_hour,
            morning_minute=config.morning_minute,
            exit_hour=config.exit_hour,
            exit_minute=config.exit_minute,
        )
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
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
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        decision = self.signal.update(
            bar_time,
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if decision.close_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if decision.entry_direction is None:
            return
        position_side = "LONG" if is_long else "SHORT" if is_short else None
        if position_side == decision.entry_direction:
            return
        side = OrderSide.BUY if decision.entry_direction == "LONG" else OrderSide.SELL
        if position_side is not None:
            self._flip(side, bar.close.as_double())
        else:
            self._enter(side, bar.close.as_double())



    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None

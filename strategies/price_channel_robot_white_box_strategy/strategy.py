from __future__ import annotations

from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Literal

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


STRATEGY_SLUG = "price-channel-robot-white-box-strategy"


ChannelAction = Literal["long", "short", "exit", "hold"]


class PriceChannelRobotWhiteBoxStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 50
    allow_long: bool = True
    allow_short: bool = True
    use_center_stop: bool = True
    from_year: PositiveInt = 1900
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    warmup_days: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class PriceChannelRobotWhiteBoxStrategy(Strategy):
    """Trade breakouts of the prior price channel and exit at its midpoint.

    The FMZ strategy places stop entries at the current highest high and lowest
    low. Orders calculated at a bar close become active for the following bar,
    so this implementation evaluates each completed bar against the channel
    formed only by earlier bars. When both boundaries are touched in one bar,
    the assumed OHLC path follows the TradingView broker emulator convention.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A breakout against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending (the port closed and
    opened in the same bar). The optional channel-midpoint exit is kept; ``stop_loss_pct``
    additionally closes when a completed bar breaches that distance from the actual average
    entry (also after a restart); a net position without a strategy position record is
    closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PriceChannelRobotWhiteBoxStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._validate_date(config.from_year, config.from_month, config.from_day, "from")
        self._validate_date(config.to_year, config.to_month, config.to_day, "to")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.channel_period)
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _validate_date(year: int, month: int, day: int, label: str) -> None:
        try:
            datetime(int(year), int(month), int(day), tzinfo=UTC)
        except ValueError as exc:
            raise ValueError(f"Invalid {label} date") from exc

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        action = self._action_for_bar(bar)
        self._record_bar(bar)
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
        if action is None or self._has_pending():
            return

        event_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        if event_time >= self._trade_end():
            self.cancel_all_orders(self.config.instrument_id)
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if event_time <= self._trade_start():
            return

        if action == "exit":
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        close = bar.close.as_double()
        if action == "long" and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif action == "short" and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _action_for_bar(self, bar: Bar) -> ChannelAction | None:
        if len(self._highs) < int(self.config.channel_period):
            return None
        return self.channel_action(
            previous_highs=tuple(self._highs),
            previous_lows=tuple(self._lows),
            open_price=bar.open.as_double(),
            high_price=bar.high.as_double(),
            low_price=bar.low.as_double(),
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
            is_short=self.portfolio.is_net_short(self.config.instrument_id),
            use_center_stop=self.config.use_center_stop,
        )

    @staticmethod
    def channel_action(
        *,
        previous_highs: tuple[float, ...],
        previous_lows: tuple[float, ...],
        open_price: float,
        high_price: float,
        low_price: float,
        is_long: bool,
        is_short: bool,
        use_center_stop: bool,
    ) -> ChannelAction:
        """Return one action from prior channel values and the current OHLC bar."""
        upper = max(previous_highs)
        lower = min(previous_lows)
        center = (upper + lower) / 2.0

        if use_center_stop and is_long and low_price <= center:
            return "exit"
        if use_center_stop and is_short and high_price >= center:
            return "exit"

        touches_upper = high_price >= upper
        touches_lower = low_price <= lower
        if touches_upper and touches_lower:
            # The second boundary on the inferred OHLC path determines the final reversal.
            return "short" if abs(open_price - upper) <= abs(open_price - lower) else "long"
        if touches_upper:
            return "long"
        if touches_lower:
            return "short"
        return "hold"

    def _record_bar(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())

    def _trade_start(self) -> datetime:
        return datetime(
            int(self.config.from_year),
            int(self.config.from_month),
            int(self.config.from_day),
            tzinfo=UTC,
        )

    def _trade_end(self) -> datetime:
        return datetime(
            int(self.config.to_year),
            int(self.config.to_month),
            int(self.config.to_day),
            23,
            59,
            tzinfo=UTC,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._exit_pending = False
        self._deferred_entry = None

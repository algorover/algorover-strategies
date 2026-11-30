from __future__ import annotations

from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


Direction = Literal["long", "short"]

STRATEGY_SLUG = "ema-bands-trend-catcher"


class EmaBandsTrendCatcherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the hourly EMA high-low channel strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 34
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00098


class EmaBandsTrendCatcher(Strategy):
    """Trade breakouts of EMA bands calculated from candle highs and lows.

    The FMZ defaults enable both trend directions and use the opposite band as
    the close condition. A breakout against an open position therefore closes
    it and opens the opposite direction after the close fill is confirmed.
    Optional FMZ exhaustion, counter-trend, and fixed-stop features default to
    disabled and are intentionally absent from the active default migration.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the legacy fixed 1 SOL trade_size maps to
    order_fraction). A reversal closes reduce-only first and opens in
    ``on_position_closed`` only when flat with no pending orders. A percent stop
    from the actual average fill (``avg_px_open``), checked on completed bars,
    cancels open orders and closes reduce-only, latching until flat with nothing
    pending. The stop is read from the live position every bar, so a position
    found after a restart is protected the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, avg-fill percent stop and exit latch.
    """

    def __init__(self, config: EmaBandsTrendCatcherConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.high_ema = ExponentialMovingAverage(config.ema_period)
        self.low_ema = ExponentialMovingAverage(config.ema_period)
        self.previous_close: float | None = None
        self.previous_high_ema: float | None = None
        self.previous_low_ema: float | None = None
        self.pending_direction: tuple[Direction, float] | None = None
        self.stopping = False
        self._exit_pending = False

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_close = self.previous_close
        previous_high_ema = self.previous_high_ema
        previous_low_ema = self.previous_low_ema
        self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            is_long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if not self._indicators_ready():
            return
        if self._has_pending():
            return

        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        direction = self._breakout_direction(
            open_price=open_price,
            close_price=close_price,
            high_ema=self.high_ema.value,
            low_ema=self.low_ema.value,
            previous_close=previous_close,
            previous_high_ema=previous_high_ema,
            previous_low_ema=previous_low_ema,
        )
        if direction is None:
            return
        self._apply_direction(direction, close_price)

    def _update_indicators(self, bar: Bar) -> None:
        self.high_ema.update_raw(bar.high.as_double())
        self.low_ema.update_raw(bar.low.as_double())
        self.previous_close = bar.close.as_double()
        self.previous_high_ema = self.high_ema.value
        self.previous_low_ema = self.low_ema.value

    def _indicators_ready(self) -> bool:
        return self.high_ema.initialized and self.low_ema.initialized

    @staticmethod
    def _breakout_direction(
        *,
        open_price: float,
        close_price: float,
        high_ema: float,
        low_ema: float,
        previous_close: float | None,
        previous_high_ema: float | None,
        previous_low_ema: float | None,
    ) -> Direction | None:
        """Return the single FMZ breakout direction for the completed bar."""

        crossed_high = open_price < high_ema and close_price > high_ema
        continued_above = (
            previous_close is not None
            and previous_high_ema is not None
            and open_price > high_ema
            and close_price > high_ema
            and previous_close <= previous_high_ema
        )
        if crossed_high or continued_above:
            return "long"

        crossed_low = open_price > low_ema and close_price < low_ema
        continued_below = (
            previous_close is not None
            and previous_low_ema is not None
            and open_price < low_ema
            and close_price < low_ema
            and previous_close >= previous_low_ema
        )
        if crossed_low or continued_below:
            return "short"
        return None

    def _apply_direction(self, direction: Direction, price: float) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            if direction == "short":
                self._reverse_to("short", price)
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            if direction == "long":
                self._reverse_to("long", price)
            return
        self._enter(direction, price)

    def _reverse_to(self, direction: Direction, price: float) -> None:
        # Close reduce-only first; open only once actually flat with nothing pending.
        self.pending_direction = (direction, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id or self.stopping:
            return
        pending = self.pending_direction
        self.pending_direction = None
        if pending is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*pending)

    def _stop_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; stateless, so it survives restarts."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.pending_direction = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, direction: Direction, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "long" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.stopping = True
        self.pending_direction = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.high_ema.reset()
        self.low_ema.reset()
        self.previous_close = None
        self.previous_high_ema = None
        self.previous_low_ema = None
        self.pending_direction = None
        self.stopping = False
        self._exit_pending = False

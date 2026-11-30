from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "intraday-buy-sell"


class IntradayBuySellConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving every numeric input from the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_upper: PositiveFloat = 75.0
    rsi_lower: PositiveFloat = 25.0
    sma_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class IntradayBuySell(Strategy):
    """Reverse between long and short positions on source-aligned SMA crosses.

    The FMZ order conditions use the prior candle against the current SMA and
    require confirmation from the current candle. Its RSI inputs only control
    chart alerts, so they remain configurable without changing order signals.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed one-unit ``trade_size``). An opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches that percentage from the actual average entry price (``avg_px_open``,
    so it survives a restart), then latches (cancel open orders, keep closing) until
    flat with nothing pending. A net position without a strategy position record is
    closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: IntradayBuySellConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.sma = SimpleMovingAverage(config.sma_period)
        self._previous_bar: Bar | None = None
        self._bar_before_previous: Bar | None = None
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
            self._process_bar(data, allow_entry=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        side = self._process_bar(bar, allow_entry=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _process_bar(self, bar: Bar, *, allow_entry: bool) -> OrderSide | None:
        """Update rolling state and return the confirmed entry side, if any."""

        prior_sma = self.sma.value if self.sma.initialized else None
        self.sma.update_raw(bar.close.as_double())

        side = None
        if (
            allow_entry
            and self.sma.initialized
            and prior_sma is not None
            and self._previous_bar is not None
            and self._bar_before_previous is not None
        ):
            side = self._entry_side(
                current_open=bar.open.as_double(),
                current_high=bar.high.as_double(),
                current_low=bar.low.as_double(),
                current_close=bar.close.as_double(),
                previous_open=self._previous_bar.open.as_double(),
                previous_high=self._previous_bar.high.as_double(),
                previous_low=self._previous_bar.low.as_double(),
                previous_close=self._previous_bar.close.as_double(),
                earlier_low=self._bar_before_previous.low.as_double(),
                earlier_close=self._bar_before_previous.close.as_double(),
                current_sma=self.sma.value,
                previous_sma=prior_sma,
            )

        self._bar_before_previous = self._previous_bar
        self._previous_bar = bar
        return side

    @staticmethod
    def _entry_side(
        *,
        current_open: float,
        current_high: float,
        current_low: float,
        current_close: float,
        previous_open: float,
        previous_high: float,
        previous_low: float,
        previous_close: float,
        earlier_low: float,
        earlier_close: float,
        current_sma: float,
        previous_sma: float,
    ) -> OrderSide | None:
        """Return BUY first, then SELL, matching the FMZ if/else precedence."""

        crossed_up = previous_close > current_sma and earlier_close <= previous_sma
        buy = (
            crossed_up
            and previous_close > previous_open
            and current_high > previous_high
            and current_close > current_open
        )
        if buy:
            return OrderSide.BUY

        crossed_down = previous_low < current_sma and earlier_low >= previous_sma
        sell = (
            crossed_down
            and previous_close < previous_open
            and current_low < previous_low
            and current_close < current_open
        )
        if sell:
            return OrderSide.SELL
        return None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.sma.reset()
        self._previous_bar = None
        self._bar_before_previous = None
        self._exit_pending = False
        self._deferred_entry = None

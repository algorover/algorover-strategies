from __future__ import annotations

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
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-valley-detector"


def macd_signal(
    previous_delta: float,
    delta: float,
) -> str | None:
    """Return the PineScript zero-cross entry direction."""
    if previous_delta <= 0.0 < delta:
        return "LONG"
    if previous_delta >= 0.0 > delta:
        return "SHORT"
    return None


def is_macd_valley(
    delta_two_bars_ago: float,
    previous_delta: float,
    delta: float,
    macd: float,
    threshold: float,
) -> bool:
    """Return whether the source alert-only MACD valley condition is true."""
    return (
        delta > previous_delta
        and previous_delta < delta_two_bars_ago
        and macd <= threshold
        and delta < 0.0
    )


class MacdValleyDetectorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the MACD valley detector and zero-cross strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    valley_macd_threshold: float = -0.4
    valley_take_profit_offset: PositiveFloat = 7.0
    long_take_profit_offset: PositiveFloat = 0.3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0147


class MacdValleyDetector(Strategy):
    """Bar-based migration of FMZ strategy 448070.

    Managed runtime contract (Strategy Refactor V3): the legacy one-unit order (and the
    doubled netting reversal) is replaced by the shared capital-fraction decision with
    the Runtime exposure snapshot. A reversal closes the opposite position reduce-only
    first and opens only once flat with nothing pending. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MacdValleyDetectorConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.valley_macd_threshold >= 0.0:
            raise ValueError("Valley MACD threshold must be negative")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_length)
        self.slow_ema = ExponentialMovingAverage(config.slow_length)
        self.signal_ema = ExponentialMovingAverage(config.signal_length)
        self.delta_history: list[float] = []
        self.active_long_target: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        close = bar.close.as_double()
        if trade:
            # A reversal that could not open before the next bar is stale; the new bar decides.
            self._deferred_entry = None
            trade_id = self.config.instrument_id
            is_long = self.portfolio.is_net_long(trade_id)
            in_position = is_long or self.portfolio.is_net_short(trade_id)
            stop_hit = in_position and self._stop_hit(high, bar.low.as_double(), is_long=is_long)
            if self._exit_pending or stop_hit:
                if self._latch_exit(in_position):
                    self.active_long_target = None
                    # Keep indicators current while the exit latch is active; no entry.
                    trade = False
        if trade and self.active_long_target is not None and self._position() == "LONG":
            if high >= self.active_long_target and not self._has_pending():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self.active_long_target = None

        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return

        macd = self.fast_ema.value - self.slow_ema.value
        self.signal_ema.update_raw(macd)
        if not self.signal_ema.initialized:
            return

        delta = macd - self.signal_ema.value
        self.delta_history.append(delta)
        if len(self.delta_history) > 3:
            self.delta_history.pop(0)
        if len(self.delta_history) < 3:
            return

        if trade and is_macd_valley(
            self.delta_history[-3],
            self.delta_history[-2],
            delta,
            macd,
            self.config.valley_macd_threshold,
        ):
            take_profit = close + self.config.valley_take_profit_offset
            self.log.info(
                f"MACD valley alert price={close} take_profit={take_profit}",
            )

        if not trade or self._has_pending():
            return
        direction = self._direction()
        if direction == "LONG":
            self.active_long_target = high + self.config.long_take_profit_offset
            self._submit_entry(OrderSide.BUY, direction, close)
        elif direction == "SHORT":
            self.active_long_target = None
            self._submit_entry(OrderSide.SELL, direction, close)

    def _direction(self) -> str | None:
        """Return the source zero-cross direction of the MACD delta."""
        return macd_signal(self.delta_history[-2], self.delta_history[-1])

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, direction: str, price: float) -> None:
        """Open from flat, or close the opposite side first and open once flat."""
        position = self._position()
        if position == direction:
            return
        if position != "FLAT":
            self._reverse(side, price)
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.delta_history.clear()
        self.active_long_target = None
        self._exit_pending = False
        self._deferred_entry = None

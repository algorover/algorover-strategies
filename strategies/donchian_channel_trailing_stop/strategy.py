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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def evaluate_cross(
    close: float,
    midpoint: float,
    previous_close: float | None,
    previous_midpoint: float | None,
) -> tuple[bool, bool]:
    """Return the upward and downward midpoint-cross signals."""
    if previous_close is None or previous_midpoint is None:
        return False, False
    long_signal = close > midpoint and previous_close <= previous_midpoint
    short_signal = close < midpoint and previous_close >= previous_midpoint
    return long_signal, short_signal


def trailing_stop_levels(
    previous_lows: tuple[float, ...],
    previous_highs: tuple[float, ...],
    previous_atr: float,
    divisor: float,
) -> tuple[float, float]:
    """Return long and short stop levels built only from completed bars."""
    return (
        min(previous_lows) - previous_atr / divisor,
        max(previous_highs) + previous_atr / divisor,
    )


STRATEGY_SLUG = "donchian-channel-trailing-stop"


class DonchianChannelTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 20
    stop_lookback: PositiveInt = 3
    stop_atr_period: PositiveInt = 20
    stop_atr_divisor: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DonchianChannelTrailingStop(Strategy):
    """Trade midpoint crosses and exit at prior-bar ATR stop levels.

    The FMZ Pine source computes its Donchian bounds from close prices and then
    shifts them by one bar. Stop levels likewise use the previous three bars and
    the previous ATR value. Orders are submitted after a completed 30-minute bar,
    matching Pine's default next-bar market execution model.

    The source exposes an ATR-length input but does not use it in executable stop
    logic; its stop ATR is hard-coded to 20. This port therefore models the actual
    calculation explicitly as ``stop_atr_period``.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    midpoint cross against an open position closes it reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders (same bar only); it never opens while the opposite
    side is live. The source ATR trailing stop is kept: a breach cancels open
    orders and closes reduce-only through a latch that repeats until actually
    flat with nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (notional_fraction
    of account balance replaced by order_fraction of initial_capital x leverage),
    close-then-open reversal and stop exit latch.
    """

    def __init__(self, config: DonchianChannelTrailingStopConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_divisor <= 0.0:
            raise ValueError("stop_atr_divisor must be positive")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.channel_period))
        self._highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._atr = AverageTrueRange(
            int(config.stop_atr_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_close: float | None = None
        self._previous_midpoint: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        midpoint = self._midpoint()
        stop_levels = self._stop_levels()
        long_signal = False
        short_signal = False
        if midpoint is not None:
            long_signal, short_signal = evaluate_cross(
                close,
                midpoint,
                self._previous_close,
                self._previous_midpoint,
            )

        if trade and stop_levels is not None:
            long_stop, short_stop = stop_levels
            self._apply_signals(
                close=close,
                long_signal=long_signal,
                short_signal=short_signal,
                long_stop=long_stop,
                short_stop=short_stop,
            )

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update_raw(high, low, close)
        self._previous_close = close
        self._previous_midpoint = midpoint

    def _midpoint(self) -> float | None:
        if len(self._closes) < int(self.config.channel_period):
            return None
        return (max(self._closes) + min(self._closes)) / 2.0

    def _stop_levels(self) -> tuple[float, float] | None:
        if (
            len(self._lows) < int(self.config.stop_lookback)
            or len(self._highs) < int(self.config.stop_lookback)
            or not self._atr.initialized
        ):
            return None
        return trailing_stop_levels(
            tuple(self._lows),
            tuple(self._highs),
            float(self._atr.value),
            float(self.config.stop_atr_divisor),
        )

    def _apply_signals(
        self,
        *,
        close: float,
        long_signal: bool,
        short_signal: bool,
        long_stop: float,
        short_stop: float,
    ) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)

        stop_hit = (is_long and close < long_stop) or (is_short and close > short_stop)
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = is_short = False

        if self._has_pending():
            return
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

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
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._previous_close = None
        self._previous_midpoint = None

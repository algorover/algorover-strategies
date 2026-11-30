from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-atr-trend-tracking"


def evaluate_entry(
    *,
    current_close: float,
    previous_close_1: float,
    previous_close_2: float,
    previous_close_3: float,
    sma_value: float,
) -> tuple[bool, bool]:
    """Return the Pine long and short entry signals, in that order."""
    lower_closes = (
        current_close < previous_close_1 < previous_close_2 < previous_close_3
    )
    higher_closes = (
        current_close > previous_close_1 > previous_close_2 > previous_close_3
    )
    return (
        current_close > sma_value and lower_closes,
        current_close < sma_value and higher_closes,
    )


def update_trailing_stop(
    *,
    long: bool,
    close: float,
    atr_value: float,
    stop_offset_multiple: float,
    previous_stop: float | None,
    initialize: bool,
) -> float:
    """Apply the Pine stop initialization or one-way trailing update."""
    offset = atr_value * stop_offset_multiple
    candidate = close - offset if long else close + offset
    if initialize or previous_stop is None:
        return candidate
    return max(candidate, previous_stop) if long else min(candidate, previous_stop)


class _PineAtr:
    """Calculate Pine ta.atr using true range and Wilder's RMA smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.reset()

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = ((self.value * (self.period - 1)) + true_range) / self.period

    def reset(self) -> None:
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []


class SmaAtrTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 100
    atr_period: PositiveInt = 10
    stop_offset_multiple: PositiveFloat = 4.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class SmaAtrTrendTracking(Strategy):
    """Trade three-bar pullbacks around an SMA with an ATR trailing stop.

    The signal and indicator values are calculated from each completed one-minute
    bar. A stop established on an earlier bar is checked against the next bar's
    full range before the close-based signal and trailing update are evaluated.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 SOL order is mapped to
    ``leverage x order_fraction`` of initial capital (median daily SOLUSDT close 75.065
    over the benchmark window 2026-05-22..2026-08-20) and every opening order goes
    through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The one-way ATR trailing stop
    remains the loss exit and is checked before the bar updates it; a hit, or an open
    position without stop state for its side (for example after a restart), cancels
    orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SmaAtrTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._atr = _PineAtr(int(config.atr_period))
        self._closes: list[float] = []
        self._long_stop: float | None = None
        self._short_stop: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        # The stop from the previous bar is checked before this bar's trailing update.
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        signals = self._signals(bar)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is not None and in_position:
            # Close reduce-only first; a new side opens only once actually flat.
            if not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        long_signal, short_signal = self._advance(bar, trade=True)
        return {"long": long_signal, "short": short_signal, "exit_long": False, "exit_short": False}

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source one-way ATR stop; a position without stop state for its side is closed."""
        stop = self._long_stop if is_long else self._short_stop
        if stop is None:
            # Restart or unknown position: the entry ATR stop is not recoverable.
            return True
        if is_long:
            return bar.low.as_double() <= stop
        return bar.high.as_double() >= stop

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._sma.update_raw(close)
        self._atr.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        self._closes.append(close)
        if len(self._closes) > 4:
            self._closes.pop(0)

        signals = (False, False)
        ready = self._sma.initialized and self._atr.initialized and len(self._closes) == 4
        if ready:
            assert self._atr.value is not None
            long_signal, short_signal = evaluate_entry(
                current_close=self._closes[3],
                previous_close_1=self._closes[2],
                previous_close_2=self._closes[1],
                previous_close_3=self._closes[0],
                sma_value=float(self._sma.value),
            )
            is_long = self.portfolio.is_net_long(self.config.instrument_id) if trade else False
            is_short = self.portfolio.is_net_short(self.config.instrument_id) if trade else False
            if trade:
                self._long_stop = update_trailing_stop(
                    long=True,
                    close=close,
                    atr_value=self._atr.value,
                    stop_offset_multiple=float(self.config.stop_offset_multiple),
                    previous_stop=self._long_stop,
                    initialize=long_signal and not is_long,
                )
                self._short_stop = update_trailing_stop(
                    long=False,
                    close=close,
                    atr_value=self._atr.value,
                    stop_offset_multiple=float(self.config.stop_offset_multiple),
                    previous_stop=self._short_stop,
                    initialize=short_signal and not is_short,
                )
                signals = (long_signal, short_signal)
        return signals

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._sma.reset()
        self._atr.reset()
        self._closes.clear()
        self._long_stop = None
        self._short_stop = None
        self._exit_pending = False
        self._deferred_entry = None

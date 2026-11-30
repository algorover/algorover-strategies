from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-cci-quantitative-strategy"


class DualCciQuantitativeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mode_discrepancy: int = 0
    interval: PositiveFloat = 0.015
    average_length: PositiveInt = 20
    lookback_length: PositiveInt = 20
    direction: int = 0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


def _population_stdev(values: list[float]) -> float:
    """Return the population standard deviation used by Pine v3 stdev."""
    average = sum(values) / len(values)
    return sqrt(sum((value - average) ** 2 for value in values) / len(values))


def _pine_median(values: list[float], length: int) -> float | None:
    """Reproduce the source's recursive median function, including length + 1 history."""
    if len(values) < length + 1:
        return None
    result = values[-1]
    for offset in range(length + 1):
        source = values[-1 - offset]
        result = source if result == 0.0 else (result + source) / 2.0
    return result


def _cross_signals(
    mci: float,
    previous_mci: float | None,
    vci: float,
    mci_two_bars_ago: float | None,
) -> tuple[bool, bool]:
    """Return long and short signals in the same order as the Pine conditions."""
    if previous_mci is None or mci_two_bars_ago is None:
        return False, False
    long_signal = previous_mci <= 0.0 < mci and vci > mci_two_bars_ago
    short_signal = previous_mci >= 0.0 > mci and vci < mci_two_bars_ago
    return long_signal, short_signal


class _DualCciSignalEngine:
    """Incrementally reproduce the FMZ VCI and MCI series from completed bars."""

    def __init__(self, average_length: int, lookback_length: int, interval: float) -> None:
        self.average_length = average_length
        self.lookback_length = lookback_length
        self.interval = interval
        history_size = average_length + lookback_length + 8
        self._obv_values: deque[float] = deque(maxlen=history_size)
        self._sma_obv_values: deque[float] = deque(maxlen=history_size)
        self._median_obv_values: deque[float] = deque(maxlen=history_size)
        self._mean_obv_values: deque[float] = deque(maxlen=history_size)
        self._median_price_values: deque[float] = deque(maxlen=history_size)
        self._mean_price_values: deque[float] = deque(maxlen=history_size)
        self._mci_values: deque[float | None] = deque(maxlen=3)
        self._previous_obv_source: float | None = None
        self._obv = 0.0
        self._ema_obv: float | None = None
        self._ema_price: float | None = None

    def update(self, bar: Bar) -> tuple[bool, bool]:
        """Advance one completed bar and return ``(long_signal, short_signal)``."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        obv_source = (open_price + high + low + close) / 4.0

        if self._previous_obv_source is not None:
            if obv_source > self._previous_obv_source:
                self._obv += volume
            elif obv_source < self._previous_obv_source:
                self._obv -= volume
        self._previous_obv_source = obv_source
        self._obv_values.append(self._obv)

        alpha = 2.0 / (self.average_length + 1.0)
        self._ema_obv = (
            self._obv
            if self._ema_obv is None
            else alpha * self._obv + (1.0 - alpha) * self._ema_obv
        )
        self._ema_price = (
            close
            if self._ema_price is None
            else alpha * close + (1.0 - alpha) * self._ema_price
        )

        if len(self._obv_values) < self.average_length:
            self._mci_values.append(None)
            return False, False
        obv_history = list(self._obv_values)
        sma_obv = sum(obv_history[-self.average_length :]) / self.average_length
        self._sma_obv_values.append(sma_obv)

        sma_history = list(self._sma_obv_values)
        median_obv = _pine_median(sma_history, self.average_length)
        if median_obv is not None:
            self._median_obv_values.append(median_obv)
        if len(sma_history) >= self.average_length:
            self._mean_obv_values.append(
                sum(sma_history[-self.average_length :]) / self.average_length,
            )

        ema_price_history = list(self._mean_price_values)
        self._mean_price_values.append(self._ema_price)
        price_series = list(self._mean_price_values)
        median_price = _pine_median(price_series, self.average_length)
        if median_price is not None:
            self._median_price_values.append(median_price)

        if (
            len(self._median_obv_values) < self.lookback_length
            or len(self._mean_obv_values) < self.lookback_length
            or len(self._median_price_values) < self.lookback_length
            or len(ema_price_history) + 1 < self.average_length + self.lookback_length
        ):
            self._mci_values.append(None)
            return False, False

        mean_price_values = list(self._mean_price_values)
        mean_price_series: list[float] = []
        if len(mean_price_values) >= self.average_length:
            for end in range(self.average_length, len(mean_price_values) + 1):
                window = mean_price_values[end - self.average_length : end]
                mean_price_series.append(sum(window) / self.average_length)
        if len(mean_price_series) < self.lookback_length:
            self._mci_values.append(None)
            return False, False

        mdv_median = _population_stdev(list(self._median_obv_values)[-self.lookback_length :])
        mdv_mean = _population_stdev(list(self._mean_obv_values)[-self.lookback_length :])
        mdp_median = _population_stdev(list(self._median_price_values)[-self.lookback_length :])
        mdp_mean = _population_stdev(mean_price_series[-self.lookback_length :])
        obv_deviation = (abs(mdv_median) + abs(mdv_mean)) / 2.0
        price_deviation = (abs(mdp_median) + abs(mdp_mean)) / 2.0
        if obv_deviation == 0.0 or price_deviation == 0.0:
            self._mci_values.append(None)
            return False, False

        vci = ((self._obv - self._ema_obv) / obv_deviation) / self.interval
        mci = ((close - self._ema_price) / price_deviation) / self.interval
        previous_mci = self._mci_values[-1] if self._mci_values else None
        mci_two_bars_ago = self._mci_values[-2] if len(self._mci_values) >= 2 else None
        signals = _cross_signals(mci, previous_mci, vci, mci_two_bars_ago)
        self._mci_values.append(mci)
        return signals


class DualCciQuantitativeStrategy(Strategy):
    """FMZ 433568 VCI/MCI zero-cross strategy using one-hour external bars.

    Strategy Refactor V3 (2026-09-25): the ohlc4 limit entry is sized by the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing the
    fixed ``trade_size``). A reversal no longer adds the open quantity to one limit order:
    it closes the open position reduce-only first and places the new limit only in
    ``on_position_closed`` once flat with no pending orders. Unfilled entries are still
    cancelled on every completed bar; a bar that had to cancel a resting order does not
    place a new entry until the venue confirms the cancel. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending.
    """

    def __init__(self, config: DualCciQuantitativeStrategyConfig) -> None:
        super().__init__(config)
        if config.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0, or 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _DualCciSignalEngine(
            int(config.average_length),
            int(config.lookback_length),
            float(config.interval),
        )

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
            self._signals.update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._signals.update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        # Pine cancels each untriggered named entry on every completed bar. A cancelled
        # order stays reserved until the venue confirms it, so no entry on such a bar.
        had_pending = self._has_pending()
        self.cancel_all_orders(self.config.instrument_id)
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()) or had_pending:
            return
        if long_signal and self.config.direction >= 0:
            self._open(OrderSide.BUY, self._ohlc4(bar))
        elif short_signal and self.config.direction <= 0:
            self._open(OrderSide.SELL, self._ohlc4(bar))

    @staticmethod
    def _ohlc4(bar: Bar) -> float:
        return (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0

    def _enter(self, side: OrderSide, price: float) -> None:
        """Place the sized ohlc4 limit entry; unfilled, it is cancelled on the next bar."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=self.instrument.make_price(price),
            ),
        )

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self._exit_pending = False
        self._deferred_entry = None
        self._signals = _DualCciSignalEngine(
            int(self.config.average_length),
            int(self.config.lookback_length),
            float(self.config.interval),
        )

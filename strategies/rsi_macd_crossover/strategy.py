from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-macd-crossover"


class _WilderRsi:
    """Incremental Wilder RSI matching Pine Script ``ta.rsi`` smoothing."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._average_gain = 0.0
        self._average_loss = 0.0
        self._previous: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return

        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._average_gain += gain
            self._average_loss += loss
            if self._count == self._period:
                self._average_gain /= self._period
                self._average_loss /= self._period
                self.initialized = True
                self._set_value()
            return

        self._average_gain = (
            self._average_gain * (self._period - 1) + gain
        ) / self._period
        self._average_loss = (
            self._average_loss * (self._period - 1) + loss
        ) / self._period
        self._set_value()

    def _set_value(self) -> None:
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)


class _MacdHistogram:
    """Incremental 12-26-9 EMA MACD histogram used by the source."""

    def __init__(self) -> None:
        self._fast = ExponentialMovingAverage(12)
        self._slow = ExponentialMovingAverage(26)
        self._signal = ExponentialMovingAverage(9)
        self.value = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return

        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            return

        self.value = macd - float(self._signal.value)
        self.initialized = True


def _entry_signals(
    previous_rsi: float,
    rsi: float,
    previous_histogram: float,
    histogram: float,
    oversold: float,
    overbought: float,
) -> tuple[bool, bool]:
    """Return long and short entries with Pine operator precedence."""

    histogram_crossed_above_zero = previous_histogram <= 0.0 and histogram > 0.0
    histogram_crossed_below_zero = previous_histogram >= 0.0 and histogram < 0.0
    rsi_crossed_above_oversold = previous_rsi <= oversold and rsi > oversold
    rsi_crossed_below_overbought = previous_rsi >= overbought and rsi < overbought
    enter_long = (
        rsi > oversold and histogram_crossed_above_zero
    ) or (
        rsi_crossed_above_oversold and histogram > 0.0
    )
    enter_short = (
        rsi < overbought and histogram_crossed_below_zero
    ) or (
        rsi_crossed_below_overbought and histogram < 0.0
    )
    return enter_long, enter_short


class RsiMacdCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 60
    rsi_oversold: PositiveInt = 40
    ema_rsi_length: PositiveInt = 10
    ema_macd_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RsiMacdCrossover(Strategy):
    """Bidirectional RSI and MACD histogram crossover strategy.

    This is a bar-close port of FMZ strategy 444963. Either an RSI threshold
    cross confirmed by the MACD histogram or a histogram zero cross confirmed
    by RSI enters the corresponding side. Opposite entries reverse the open
    position. The two source EMA inputs only control plots, so they are retained
    in the configuration but do not affect orders. The source defines no stop
    loss or take-profit rule.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An opposite signal closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.
    Because the source has no loss exit, V3 adds ``stop_loss_pct`` from the actual average
    entry price (restart safe); a breach, or a position without a strategy record, cancels
    open orders and latches reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: RsiMacdCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought > 100:
            raise ValueError("rsi_overbought must be no greater than 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._reset_indicators()

    def _reset_indicators(self) -> None:
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._macd_histogram = _MacdHistogram()
        self._previous_rsi: float | None = None
        self._previous_histogram: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        signals = self._advance(close)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        enter_long, enter_short = signals
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, close: float) -> tuple[bool, bool] | None:
        self._rsi.update(close)
        self._macd_histogram.update(close)
        if not self._rsi.initialized or not self._macd_histogram.initialized:
            return None

        if self._previous_rsi is None or self._previous_histogram is None:
            self._previous_rsi = self._rsi.value
            self._previous_histogram = self._macd_histogram.value
            return None

        result = _entry_signals(
            self._previous_rsi,
            self._rsi.value,
            self._previous_histogram,
            self._macd_histogram.value,
            float(self.config.rsi_oversold),
            float(self.config.rsi_overbought),
        )
        self._previous_rsi = self._rsi.value
        self._previous_histogram = self._macd_histogram.value
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit: ``stop_loss_pct`` from the actual average entry price (restart safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        self._reset_indicators()
        self._exit_pending = False
        self._deferred_entry = None

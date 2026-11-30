from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _simple_average(values: deque[float], length: int) -> float | None:
    """Return a simple average only after the requested window is full."""
    if len(values) < length:
        return None
    return sum(tuple(values)[-length:]) / length


def evaluate_signals(
    highs: tuple[float, ...],
    rsi_values: tuple[float, ...],
    rsi_average: float | None,
    close: float,
    ma55: float | None,
    previous_close: float | None,
    previous_ma55: float | None,
) -> tuple[bool, bool]:
    """Return ``(buy_signal, sell_signal)`` for a completed source bar."""
    buy_signal = (
        len(highs) == 4
        and len(rsi_values) == 3
        and rsi_average is not None
        and rsi_values[-1] > rsi_average
        and rsi_values[-1] > rsi_values[-2] > rsi_values[-3]
        and highs[-1] > highs[-2] > highs[-3] > highs[-4]
    )
    sell_signal = (
        ma55 is not None
        and previous_close is not None
        and previous_ma55 is not None
        and close < ma55
        and previous_close >= previous_ma55
    )
    return buy_signal, sell_signal


STRATEGY_SLUG = "rsi-trend-breakthrough-momentum"


class RsiTrendBreakthroughMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma21_length: PositiveInt = 21
    ma55_length: PositiveInt = 55
    ma144_length: PositiveInt = 144
    rsi_length: PositiveInt = 13
    rsi_avg_length: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 180
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class RsiTrendBreakthroughMomentum(Strategy):
    """Long-only daily RSI momentum strategy migrated from FMZ 477550.

    Entry requires four rising highs, three rising RSI readings, and RSI above
    its simple average. A downward close crossover of the 55-bar SMA exits the
    position. The 21-bar and 144-bar averages remain calculated because they
    are source inputs, but the active Pine conditions do not use them.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: RsiTrendBreakthroughMomentumConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._closes: deque[float] = deque(maxlen=int(config.ma144_length))
        self._highs: deque[float] = deque(maxlen=4)
        self._rsi_values: deque[float] = deque(maxlen=3)
        self._rsi_average_values: deque[float] = deque(maxlen=int(config.rsi_avg_length))
        self._previous_close: float | None = None
        self._previous_ma55: float | None = None
        self._ma21: float | None = None
        self._ma55: float | None = None
        self._ma144: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        buy_signal, sell_signal = self._advance(bar)
        if datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc).year < 2007:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or is_short or self._loss_exit_hit(
                entry, bar.high.as_double(), bar.low.as_double(), is_long=True,
            ):
                self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = False
        if buy_signal and not is_long and not self._has_pending_orders():
            self._enter_long(bar.close.as_double())

        if sell_signal and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Advance indicators and return the two completed-bar signal flags."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        previous_close = self._previous_close
        previous_ma55 = self._previous_ma55

        self._closes.append(close)
        self._highs.append(high)
        self._ma21 = _simple_average(self._closes, int(self.config.ma21_length))
        self._ma55 = _simple_average(self._closes, int(self.config.ma55_length))
        self._ma144 = _simple_average(self._closes, int(self.config.ma144_length))

        self._rsi.update_raw(close)
        if self._rsi.initialized:
            rsi_now = float(self._rsi.value)
            self._rsi_values.append(rsi_now)
            self._rsi_average_values.append(rsi_now)
        rsi_average = _simple_average(
            self._rsi_average_values,
            int(self.config.rsi_avg_length),
        )
        signals = evaluate_signals(
            tuple(self._highs),
            tuple(self._rsi_values),
            rsi_average,
            close,
            self._ma55,
            previous_close,
            previous_ma55,
        )
        self._previous_close = close
        self._previous_ma55 = self._ma55
        return signals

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()
        self._highs.clear()
        self._rsi_values.clear()
        self._rsi_average_values.clear()
        self._previous_close = None
        self._previous_ma55 = None
        self._ma21 = None
        self._ma55 = None
        self._ma144 = None
        self._exit_pending = False

from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-macd-crossover-date-adjustable-quantitative-trading-strategy"


def _crossed_over(previous_value: float, previous_signal: float, value: float, signal: float) -> bool:
    """Return whether value crossed strictly above signal on the latest update."""
    return previous_value <= previous_signal and value > signal


def _crossed_under(previous_value: float, previous_signal: float, value: float, signal: float) -> bool:
    """Return whether value crossed strictly below signal on the latest update."""
    return previous_value >= previous_signal and value < signal


class _MacdSmaSignal:
    """Compute two seeded EMAs and an SMA signal without extension-type introspection."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        self._fast_alpha = 2.0 / (fast_length + 1.0)
        self._slow_alpha = 2.0 / (slow_length + 1.0)
        self._signal_values: deque[float] = deque(maxlen=signal_length)
        self._signal_length = signal_length
        self._fast_value: float | None = None
        self._slow_value: float | None = None
        self.value = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._signal_values) == self._signal_length

    def update(self, close: float) -> None:
        if self._fast_value is None or self._slow_value is None:
            self._fast_value = close
            self._slow_value = close
        else:
            self._fast_value += self._fast_alpha * (close - self._fast_value)
            self._slow_value += self._slow_alpha * (close - self._slow_value)
        self.value = self._fast_value - self._slow_value
        self._signal_values.append(self.value)
        if self.initialized:
            self.signal = sum(self._signal_values) / self._signal_length


class DualMovingAverageMacdCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 8
    slow_length: PositiveInt = 16
    signal_length: PositiveInt = 11
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMovingAverageMacdCrossoverStrategy(Strategy):
    """Trade long on an EMA-MACD cross and exit on the opposite cross or bracket.

    The source uses daily bars, EMA lengths 8 and 16, an 11-period SMA signal,
    a 1 percent stop, and a 2 percent take-profit. Its date inputs are inactive
    because the source assigns the date-range predicate to true.

    Strategy Refactor V3 (2026-09-25): the long entry is sized by the shared
    managed capital fraction with the Runtime exposure snapshot, and a bracket
    breach latches a reduce-only close (cancelling open orders) until the
    position is actually flat with no pending orders.
    """

    def __init__(self, config: DualMovingAverageMacdCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if not 0.0001 <= config.stop_loss_pct <= 1.0:
            raise ValueError("stop_loss_pct must be in [0.0001, 1]")
        if config.take_profit_pct > 1.0:
            raise ValueError("take_profit_pct must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = self._new_macd()
        self._previous_value: float | None = None
        self._previous_signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def _new_macd(self) -> _MacdSmaSignal:
        return _MacdSmaSignal(
            int(self.config.fast_length),
            int(self.config.slow_length),
            int(self.config.signal_length),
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        signal = self._advance(close, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # The exit latch runs before the pending-order check so it keeps closing.
        if self._exit_pending:
            self._latch_exit(is_long)
            return
        if self._has_pending():
            return

        if is_long and self._stop_price <= 0.0:
            # Position without a known bracket (restart/external): anchor it on the fill.
            average_entry = self._average_entry()
            if average_entry is not None:
                self._set_bracket(average_entry)
        if is_long and self._bracket_hit(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        ):
            self._latch_exit(is_long)
            return

        if signal == "buy" and not is_long:
            self._enter_long(close)
            self._set_bracket(close)
        elif signal == "sell" and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()

    def _advance(self, close: float, *, trade: bool) -> str | None:
        previous_value = self._previous_value
        previous_signal = self._previous_signal
        self._macd.update(close)
        if not self._macd.initialized:
            return None

        value = self._macd.value
        signal = self._macd.signal
        self._previous_value = value
        self._previous_signal = signal
        if not trade or previous_value is None or previous_signal is None:
            return None
        if _crossed_over(previous_value, previous_signal, value, signal):
            return "buy"
        if _crossed_under(previous_value, previous_signal, value, signal):
            return "sell"
        return None

    def _latch_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._clear_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _set_bracket(self, entry_price: float) -> None:
        self._stop_price = entry_price * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit_price = entry_price * (1.0 + float(self.config.take_profit_pct))

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self._exit_pending = False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd = self._new_macd()
        self._previous_value = None
        self._previous_signal = None
        self._clear_bracket()
        self._exit_pending = False

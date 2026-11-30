from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-multi-filter-intraday"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left >= previous_right and left < right


def source_signals(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    rsi: float,
    fast_sma: float,
    slow_sma: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool, bool, bool]:
    """Return `(enter_long, exit_long, enter_short, exit_short)` from the source rules."""
    crossed_up = crossover(previous_macd, previous_signal, macd, signal)
    crossed_down = crossunder(previous_macd, previous_signal, macd, signal)
    return (
        crossed_up and rsi < rsi_overbought and fast_sma > slow_sma,
        crossed_down or rsi > rsi_overbought,
        crossed_down and rsi > rsi_oversold and fast_sma < slow_sma,
        crossed_up or rsi < rsi_oversold,
    )


class _SimpleMovingAverage:
    """Maintain the exact fixed-window average used by PineScript `ta.sma`."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _Macd:
    """Maintain the PineScript MACD line and its exponential signal line."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class _RelativeStrengthIndex:
    """Maintain PineScript RSI using Wilder averages after the initial mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.count = 0
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return
        change = close - self.previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self.previous_close = close
        if self.count < self.period:
            self.average_gain += gain / self.period
            self.average_loss += loss / self.period
            self.count += 1
        else:
            self.average_gain += (gain - self.average_gain) / self.period
            self.average_loss += (loss - self.average_loss) / self.period
        if not self.initialized:
            return
        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.count = 0
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0


class MacdRsiMultiFilterIntradayConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD and RSI multi-filter strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    fast_sma_length: PositiveInt = 50
    slow_sma_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.446442


class MacdRsiMultiFilterIntradayStrategy(Strategy):
    """Bar-based migration of FMZ strategy 453653.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit quantity plus the open quantity on reversal). An opposite entry closes
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The source has no loss exit, so ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: MacdRsiMultiFilterIntradayConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("Fast SMA length must be less than slow SMA length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("RSI oversold level must be below the overbought level")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_smoothing)
        self.rsi = _RelativeStrengthIndex(config.rsi_length)
        self.fast_sma = _SimpleMovingAverage(config.fast_sma_length)
        self.slow_sma = _SimpleMovingAverage(config.slow_sma_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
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
        if signals is None or self._has_pending():
            return
        enter_long, exit_long, enter_short, exit_short = signals
        close = bar.close.as_double()
        if enter_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif enter_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        elif (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self.macd.update_raw(close)
        self.rsi.update_raw(close)
        self.fast_sma.update_raw(close)
        self.slow_sma.update_raw(close)
        if not self.macd.initialized:
            return None

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not (
            trade
            and previous_macd is not None
            and previous_signal is not None
            and self.rsi.initialized
            and self.fast_sma.initialized
            and self.slow_sma.initialized
        ):
            return None

        return source_signals(
            previous_macd=previous_macd,
            previous_signal=previous_signal,
            macd=macd,
            signal=signal,
            rsi=self.rsi.value,
            fast_sma=self.fast_sma.value,
            slow_sma=self.slow_sma.value,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self.macd.reset()
        self.rsi.reset()
        self.fast_sma.reset()
        self.slow_sma.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._exit_pending = False
        self._deferred_entry = None

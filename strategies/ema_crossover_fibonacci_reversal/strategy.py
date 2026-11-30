from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-crossover-fibonacci-reversal"


class EmaCrossoverFibonacciReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Parameters that map directly to the executable Pine strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 50
    rsi_period: PositiveInt = 14
    lookback_period: PositiveInt = 20
    fibonacci_lower: PositiveFloat = 0.5
    fibonacci_upper: PositiveFloat = 0.618
    rsi_oversold: PositiveFloat = 30.0
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    entry_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class EmaCrossoverFibonacciReversal(Strategy):
    """Port the FMZ Pine signals and its close-relative exit updates.

    The breakout comparisons deliberately include the current bar, matching
    Pine's rolling functions. They are therefore normally unreachable because
    a close cannot exceed its own high or fall below its own low.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the fixed one-unit quantity).
    Opposite signals close reduce-only first and open in ``on_position_closed`` only when
    flat with nothing pending. The source close-relative exit is re-anchored every bar, so
    the added ``entry_stop_loss_pct`` loss exit (not in the source) closes when a completed
    bar breaches that percentage from the actual average entry price (read from the cache
    each bar, so it also covers a position found after a restart). Exits cancel open
    orders and latch a reduce-only close until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    entry_stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaCrossoverFibonacciReversalConfig) -> None:
        super().__init__(config)
        if config.fibonacci_lower >= config.fibonacci_upper:
            raise ValueError("fibonacci_lower must be less than fibonacci_upper")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("take_profit_pct", "stop_loss_pct", "entry_stop_loss_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._highs: deque[float] = deque(maxlen=config.lookback_period)
        self._lows: deque[float] = deque(maxlen=config.lookback_period)
        self._closes: deque[float] = deque(
            maxlen=max(config.lookback_period, config.rsi_period),
        )
        self._previous_close: float | None = None
        self._previous_ema: float | None = None
        self._exit_reference_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A deferred reversal belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        # Pine's prior close-relative exit order remains active during this bar; the
        # entry stop is measured from the actual average fill.
        exit_hit = in_position and (
            self._exit_hit(is_long, high, low) or self._entry_stop_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position) or exit_hit:
                self._advance(bar)
                self._exit_reference_close = close
                return
            is_long = is_short = in_position = False

        long_signal, short_signal = self._advance(bar)
        self._exit_reference_close = close
        if self._has_pending():
            return

        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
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

    def _entry_stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.entry_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Consume one bar and return `(long_signal, short_signal)`."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_ema = self._previous_ema

        self.ema.update_raw(close)
        self.rsi.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._previous_close = close
        self._previous_ema = self.ema.value

        if (
            previous_close is None
            or previous_ema is None
            or not self.ema.initialized
            or not self.rsi.initialized
            or len(self._highs) < self.config.lookback_period
            or len(self._closes) < self.config.rsi_period
        ):
            return False, False

        highest_high = max(self._highs)
        lowest_low = min(self._lows)
        fib_range = highest_high - lowest_low
        fib_lower = lowest_low + fib_range * float(self.config.fibonacci_lower)
        fib_upper = lowest_low + fib_range * float(self.config.fibonacci_upper)
        return self._conditions(
            high=high,
            low=low,
            close=close,
            ema=self.ema.value,
            previous_close=previous_close,
            previous_ema=previous_ema,
            rsi=self.rsi.value,
            lowest_close=min(list(self._closes)[-self.config.rsi_period :]),
            highest_high=highest_high,
            lowest_low=lowest_low,
            fib_lower=fib_lower,
            fib_upper=fib_upper,
            rsi_oversold=float(self.config.rsi_oversold),
        )

    @staticmethod
    def _conditions(
        *,
        high: float,
        low: float,
        close: float,
        ema: float,
        previous_close: float,
        previous_ema: float,
        rsi: float,
        lowest_close: float,
        highest_high: float,
        lowest_low: float,
        fib_lower: float,
        fib_upper: float,
        rsi_oversold: float,
    ) -> tuple[bool, bool]:
        """Evaluate Pine conditions and return `(long_signal, short_signal)`."""

        continuation = close > ema and previous_close <= previous_ema
        ema_rejection = high > ema and close < ema
        fibonacci_rejection = fib_lower <= close <= fib_upper
        rsi_divergence = rsi < rsi_oversold and close == lowest_close
        lower_low_breakout = close < lowest_low
        higher_high_breakout = close > highest_high
        long_signal = (
            continuation
            or ema_rejection
            or fibonacci_rejection
            or rsi_divergence
            or higher_high_breakout
        ) and close > ema
        short_signal = (
            continuation
            or ema_rejection
            or fibonacci_rejection
            or rsi_divergence
            or lower_low_breakout
        ) and close < ema
        return long_signal, short_signal

    def _exit_hit(self, is_long: bool, high: float, low: float) -> bool:
        reference = self._exit_reference_close
        if reference is None:
            return False
        take_profit = float(self.config.take_profit_pct) / 100.0
        stop_loss = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            return high >= reference * (1.0 + take_profit) or low <= reference * (1.0 - stop_loss)
        return low <= reference * (1.0 - take_profit) or high >= reference * (1.0 + stop_loss)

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
        self.ema.reset()
        self.rsi.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._previous_close = None
        self._previous_ema = None
        self._exit_reference_close = None
        self._exit_pending = False
        self._deferred_entry = None

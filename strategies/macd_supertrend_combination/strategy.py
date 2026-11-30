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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-supertrend-combination"


class _PineEma:
    """Calculate a Pine-style EMA using an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _PineRma:
    """Calculate a Pine-style RMA using an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = (value + (self.length - 1) * self.value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class MacdSupertrendCombinationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 453271."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    supertrend_atr_length: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.074


class MacdSupertrendCombinationStrategy(Strategy):
    """Trade persistent MACD regimes when the matching SuperTrend band confirms direction.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed one-unit order (and
    the doubled netting reversal) is replaced by the shared capital-fraction decision
    with the Runtime exposure snapshot. A reversal closes the opposite position
    reduce-only first and opens only once flat with nothing pending. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending; no entry on that
    path.
    """

    def __init__(self, config: MacdSupertrendCombinationStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._fast_ema = _PineEma(config.fast_length)
        self._slow_ema = _PineEma(config.slow_length)
        self._signal_ema = _PineEma(config.signal_length)
        self._atr = _PineRma(config.supertrend_atr_length)
        self._previous_close: float | None = None
        self._previous_supertrend: float | None = None
        self._final_upper: float | None = None
        self._final_lower: float | None = None
        self._supertrend_direction: int | None = None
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        """Update source indicators and optionally act after the completed bar."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        macd, signal, supertrend = self._update_indicators(high=high, low=low, close=close)
        if not trade:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if macd is None or signal is None or supertrend is None:
            return
        if self._has_pending():
            return

        long_condition, short_condition, exit_long, exit_short = self._signals(
            close=close,
            macd=macd,
            signal=signal,
            supertrend=supertrend,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_condition and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            return
        if short_condition and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            return
        if (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_indicators(
        self,
        *,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, float | None]:
        """Return the current MACD line, signal line, and active SuperTrend band."""
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self._signal_ema.update(macd)

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        atr = self._atr.update(true_range)
        supertrend = self._update_supertrend(
            high=high,
            low=low,
            close=close,
            atr=atr,
        )
        self._previous_close = close
        self._previous_supertrend = supertrend
        return macd, signal, supertrend

    def _update_supertrend(
        self,
        *,
        high: float,
        low: float,
        close: float,
        atr: float | None,
    ) -> float | None:
        """Update the Pine built-in SuperTrend equivalent and return its active band."""
        if atr is None:
            return None
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.config.supertrend_factor * atr
        basic_lower = midpoint - self.config.supertrend_factor * atr
        previous_upper = self._final_upper
        previous_lower = self._final_lower
        previous_close = self._previous_close

        if previous_upper is None or previous_close is None or previous_close > previous_upper:
            final_upper = basic_upper
        else:
            final_upper = min(basic_upper, previous_upper)
        if previous_lower is None or previous_close is None or previous_close < previous_lower:
            final_lower = basic_lower
        else:
            final_lower = max(basic_lower, previous_lower)

        if self._supertrend_direction is None or previous_upper is None:
            direction = 1
        elif self._previous_supertrend == previous_upper:
            direction = -1 if close > final_upper else 1
        else:
            direction = 1 if close < final_lower else -1

        self._final_upper = final_upper
        self._final_lower = final_lower
        self._supertrend_direction = direction
        return final_lower if direction < 0 else final_upper

    @staticmethod
    def _signals(
        *,
        close: float,
        macd: float,
        signal: float,
        supertrend: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Return long entry, short entry, long exit, and short exit flags."""
        macd_bullish = macd > signal
        macd_bearish = signal > macd
        return (
            macd_bullish and supertrend < close,
            macd_bearish and supertrend > close,
            macd_bearish,
            macd_bullish,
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for indicator in (self._fast_ema, self._slow_ema, self._signal_ema, self._atr):
            indicator.reset()
        self._previous_close = None
        self._previous_supertrend = None
        self._final_upper = None
        self._final_lower = None
        self._supertrend_direction = None
        self._exit_pending = False
        self._deferred_entry = None

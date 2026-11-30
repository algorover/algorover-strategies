from __future__ import annotations

from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma10-30-atr-rsi"


class Sma1030AtrRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 30
    rsi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    long_atr_multiplier: PositiveFloat = 3.0
    short_atr_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class _WilderAtr:
    """Compute Pine-compatible ATR with Wilder's moving average."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self.initialized = False
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if not self.initialized:
            self._seed.append(true_range)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
                self.initialized = True
            return
        self.value = (self.value * (self.length - 1) + true_range) / self.length

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._previous_close = None
        self._seed.clear()


class Sma1030AtrRsi(Strategy):
    """Trade SMA 10/30 crosses with RSI confirmation and fixed ATR brackets.

    This is the native bar-based port of FMZ strategy 436783. A bullish cross
    enters long only when RSI is above the threshold; a bearish cross enters
    short only when RSI is below it. Bracket prices are frozen from the signal
    bar, matching the source rather than trailing on later bars. The source uses
    three ATRs for long brackets and two ATRs for short brackets.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 ETH order is mapped to
    ``leverage x order_fraction`` of initial capital (median daily ETHUSDT close
    1860.175 over the benchmark window) and every opening order goes through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. The source
    one-order net reversal (twice the quantity) is replaced by a reduce-only close first;
    the new side opens only in ``on_position_closed`` once flat with nothing pending. The
    frozen ATR stop/take levels remain the loss exit; any bracket hit, or an open position
    without bracket state (for example after a restart, when the signal-bar ATR is not
    recoverable), cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: Sma1030AtrRsiConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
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
        self._last_levels: dict[str, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._atr = _WilderAtr(int(config.atr_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None
        self._bracket_side: Literal["long", "short"] | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        long_signal, short_signal, brackets = self._advance(bar, trade=True)
        self._last_levels = brackets
        return {"long": long_signal, "short": short_signal,
                "exit_long": False, "exit_short": False}

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, dict[str, float]]:
        """Advance indicators and return long, short, and signal-bar brackets."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)

        long_signal = False
        short_signal = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            long_signal, short_signal = self._cross_signals(
                previous_fast=previous_fast,
                previous_slow=previous_slow,
                fast=float(self._fast.value),
                slow=float(self._slow.value),
                rsi=float(self._rsi.value),
                threshold=float(self.config.rsi_threshold),
            )

        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = float(self._fast.value)
            self._previous_slow = float(self._slow.value)
        brackets = self._bracket_levels(
            high=high,
            low=low,
            atr=self._atr.value,
            long_multiplier=float(self.config.long_atr_multiplier),
            short_multiplier=float(self.config.short_atr_multiplier),
        )
        return long_signal, short_signal, brackets

    @staticmethod
    def _cross_signals(
        *,
        previous_fast: float,
        previous_slow: float,
        fast: float,
        slow: float,
        rsi: float,
        threshold: float,
    ) -> tuple[bool, bool]:
        long_signal = previous_fast <= previous_slow and fast > slow and rsi > threshold
        short_signal = previous_fast >= previous_slow and fast < slow and rsi < threshold
        return long_signal, short_signal

    @staticmethod
    def _bracket_levels(
        *,
        high: float,
        low: float,
        atr: float,
        long_multiplier: float,
        short_multiplier: float,
    ) -> dict[str, float]:
        return {
            "long_stop": low - atr * long_multiplier,
            "long_take": high + atr * long_multiplier,
            "short_stop": high + atr * short_multiplier,
            "short_take": low - atr * short_multiplier,
        }

    def _set_bracket(self, side: Literal["long", "short"], levels: dict[str, float]) -> None:
        self._bracket_side = side
        self._stop_price = levels[f"{side}_stop"]
        self._take_price = levels[f"{side}_take"]

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Frozen source ATR bracket; a position without bracket state is closed."""
        side = "long" if is_long else "short"
        if self._stop_price is None or self._take_price is None or self._bracket_side != side:
            # Restart or unknown position: the signal-bar ATR levels are not recoverable.
            return True
        if is_long:
            return bar.low.as_double() <= self._stop_price or bar.high.as_double() >= self._take_price
        return bar.high.as_double() >= self._stop_price or bar.low.as_double() <= self._take_price

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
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
        if self._last_levels is not None:
            self._set_bracket("long" if side == OrderSide.BUY else "short", self._last_levels)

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

    def _clear_bracket(self) -> None:
        self._stop_price = None
        self._take_price = None
        self._bracket_side = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self._atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
        self._last_levels = None

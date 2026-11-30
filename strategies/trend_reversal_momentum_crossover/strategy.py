from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-reversal-momentum-crossover"


SignalSide = Literal[-1, 0, 1]
TradeDirection = Literal["Both", "Long", "Short"]


class SourceEma:
    """Calculate Pine-style EMA values from the first available observation."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderRma:
    """Calculate Pine-compatible RMA values seeded with a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceRsi:
    """Calculate the fixed 14-period RSI used by the source signals."""

    def __init__(self, period: int = 14) -> None:
        self._gains = WilderRma(period)
        self._losses = WilderRma(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self._previous_close is not None:
            change = close - self._previous_close
            gain = self._gains.update(max(change, 0.0))
            loss = self._losses.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                if loss == 0.0:
                    self.value = 100.0
                elif gain == 0.0:
                    self.value = 0.0
                else:
                    self.value = 100.0 - 100.0 / (1.0 + gain / loss)
        self._previous_close = close

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous_close = None
        self.value = None


class SourceAdx:
    """Reproduce the source RMA directional indexes and SMA-smoothed ADX."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._tr = WilderRma(period)
        self._plus_dm = WilderRma(period)
        self._minus_dm = WilderRma(period)
        self._dx: deque[float] = deque(maxlen=period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is not None:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            up = high - self._previous_high  # type: ignore[operator]
            down = self._previous_low - low  # type: ignore[operator]
            tr = self._tr.update(true_range)
            plus_dm = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_dm = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if tr and plus_dm is not None and minus_dm is not None:
                self.plus_di = 100.0 * plus_dm / tr
                self.minus_di = 100.0 * minus_dm / tr
                total = self.plus_di + self.minus_di
                self._dx.append(100.0 * abs(self.plus_di - self.minus_di) / (total or 1.0))
                if len(self._dx) == self.period:
                    self.value = sum(self._dx) / self.period
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._dx.clear()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.plus_di = None
        self.minus_di = None
        self.value = None


class SourcePivots:
    """Expose confirmed pivot levels only after the configured right-hand bars."""

    def __init__(self, left_bars: int, right_bars: int) -> None:
        if left_bars <= 0 or right_bars <= 0:
            raise ValueError("pivot widths must be positive")
        self.left_bars = left_bars
        self.right_bars = right_bars
        width = left_bars + right_bars + 1
        self._highs: deque[float] = deque(maxlen=width)
        self._lows: deque[float] = deque(maxlen=width)
        self.resistance: float | None = None
        self.support: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return
        center = self.left_bars
        pivot_high = self._highs[center]
        pivot_low = self._lows[center]
        if pivot_high == max(self._highs):
            self.resistance = pivot_high
        if pivot_low == min(self._lows):
            self.support = pivot_low

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.resistance = None
        self.support = None


def source_signal(
    *,
    previous_macd: float,
    macd: float,
    previous_signal: float,
    signal: float,
    close: float,
    resistance: float,
    support: float,
    rsi: float,
    plus_di: float,
    minus_di: float,
    adx: float,
) -> SignalSide:
    """Return the source signal direction, with 1 for long and -1 for short."""
    crossed_above = macd > signal and previous_macd <= previous_signal
    crossed_below = macd < signal and previous_macd >= previous_signal
    if crossed_above and close > resistance and rsi > 50.0 and plus_di > minus_di and adx > 20.0:
        return 1
    if crossed_below and close < support and rsi < 50.0 and plus_di < minus_di and adx > 20.0:
        return -1
    return 0


def configured_entry_side(
    signal: SignalSide,
    *,
    inverse_strategy: bool,
    direction: TradeDirection,
) -> SignalSide:
    """Apply the source inversion first, then its allowed entry direction."""
    target: SignalSide = -signal if inverse_strategy else signal  # type: ignore[assignment]
    if direction == "Long" and target != 1:
        return 0
    if direction == "Short" and target != -1:
        return 0
    return target


def exit_decision(
    *,
    side: SignalSide,
    entry_price: float,
    high: float,
    low: float,
    first_target_taken: bool,
    take_profit_1_pct: float,
    take_profit_2_pct: float,
    stop_loss_pct: float,
) -> Literal["stop", "target_1", "target_2"] | None:
    """Return the next source exit action, prioritizing the protective stop."""
    if side == 0:
        return None
    direction = float(side)
    stop = entry_price * (1.0 - direction * stop_loss_pct / 100.0)
    target_1 = entry_price * (1.0 + direction * take_profit_1_pct / 100.0)
    target_2 = entry_price * (1.0 + direction * take_profit_2_pct / 100.0)
    stop_hit = low <= stop if side == 1 else high >= stop
    if first_target_taken:
        stop_hit = low <= entry_price if side == 1 else high >= entry_price
    if stop_hit:
        return "stop"
    if first_target_taken:
        target_hit = high >= target_2 if side == 1 else low <= target_2
        return "target_2" if target_hit else None
    target_hit = high >= target_1 if side == 1 else low <= target_1
    return "target_1" if target_hit else None


class TrendReversalMomentumCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 437027."""

    instrument_id: InstrumentId
    bar_type: BarType
    inverse_strategy: bool = False
    direction: TradeDirection = "Both"
    left_bars: PositiveInt = 6
    right_bars: PositiveInt = 6
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 7
    sell_qty_pct: PositiveFloat = 50.0
    adx_length: PositiveInt = 14
    long_take_profit_1_pct: PositiveFloat = 6.0
    long_take_profit_2_pct: PositiveFloat = 12.0
    long_stop_loss_pct: PositiveFloat = 3.0
    short_take_profit_1_pct: PositiveFloat = 6.0
    short_take_profit_2_pct: PositiveFloat = 12.0
    short_stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0768
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1


class TrendReversalMomentumCrossoverStrategy(Strategy):
    """One-hour pivot breakout strategy gated by MACD, RSI, and ADX.

    V3: the source fixed 1 BTC order is mapped to ``order_fraction`` of ``initial_capital`` x
    ``leverage`` (1 BTC x median daily close 63939.3 USDT over 2026-05-22..2026-08-20 /
    (100000 USDT x 10)) under the Runtime exposure cap. Entries only open when flat with no
    working order. The source stop / final target latch reduce-only closes until flat; a
    position without a recoverable entry price after restart is closed.
    """

    def __init__(self, config: TrendReversalMomentumCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for field in ("long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.1 <= getattr(config, field) < 100.0:
                raise ValueError(f"{field} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.fast_ema = SourceEma(config.macd_fast)
        self.slow_ema = SourceEma(config.macd_slow)
        self.signal_ema = SourceEma(config.macd_signal)
        self.rsi = SourceRsi()
        self.adx = SourceAdx(config.adx_length)
        self.pivots = SourcePivots(config.left_bars, config.right_bars)
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._tracked_side: SignalSide = 0
        self._entry_price: float | None = None
        self._first_target_taken = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        macd = fast - slow
        signal = self.signal_ema.update(macd)
        self.rsi.update(close)
        self.adx.update(high, low, close)
        self.pivots.update(high, low)

        side = self._current_side()
        if side == 0:
            self._tracked_side = 0
            self._entry_price = None
            self._first_target_taken = False
        elif side != self._tracked_side:
            self._tracked_side = side
            self._entry_price = self._position_average_price()
            self._first_target_taken = False

        if allow_orders:
            # A position without a recoverable entry price (no strategy position record after
            # a restart) is closed rather than held without its source stop.
            if self._exit_pending or (side != 0 and self._entry_price is None):
                if self._latch_exit(side != 0):
                    self._previous_macd = macd
                    self._previous_signal = signal
                    return
                side = 0
            if side != 0:
                self._manage_exit(side, high, low)
            elif not self._has_pending():
                self._try_entry(macd, signal, close)

        self._previous_macd = macd
        self._previous_signal = signal

    def _try_entry(self, macd: float, signal: float, close: float) -> None:
        if (
            self._previous_macd is None
            or self._previous_signal is None
            or self.rsi.value is None
            or self.adx.value is None
            or self.adx.plus_di is None
            or self.adx.minus_di is None
            or self.pivots.resistance is None
            or self.pivots.support is None
        ):
            return
        raw_signal = source_signal(
            previous_macd=self._previous_macd,
            macd=macd,
            previous_signal=self._previous_signal,
            signal=signal,
            close=close,
            resistance=self.pivots.resistance,
            support=self.pivots.support,
            rsi=self.rsi.value,
            plus_di=self.adx.plus_di,
            minus_di=self.adx.minus_di,
            adx=self.adx.value,
        )
        target = configured_entry_side(
            raw_signal,
            inverse_strategy=self.config.inverse_strategy,
            direction=self.config.direction,
        )
        if target != 0:
            self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, close)

    def _manage_exit(self, side: SignalSide, high: float, low: float) -> None:
        assert self._entry_price is not None
        if side == 1:
            take_profit_1 = float(self.config.long_take_profit_1_pct)
            take_profit_2 = float(self.config.long_take_profit_2_pct)
            stop_loss = float(self.config.long_stop_loss_pct)
        else:
            take_profit_1 = float(self.config.short_take_profit_1_pct)
            take_profit_2 = float(self.config.short_take_profit_2_pct)
            stop_loss = float(self.config.short_stop_loss_pct)
        action = exit_decision(
            side=side,
            entry_price=self._entry_price,
            high=high,
            low=low,
            first_target_taken=self._first_target_taken,
            take_profit_1_pct=take_profit_1,
            take_profit_2_pct=take_profit_2,
            stop_loss_pct=stop_loss,
        )
        if action is None:
            return
        if action == "target_1":
            quantity = self._open_quantity() * float(self.config.sell_qty_pct) / 100.0
            self._submit_market(-side, quantity, reduce_only=True)  # type: ignore[arg-type]
            self._first_target_taken = True
            return
        # Stop or final target: cancel working orders and latch reduce-only closes until flat.
        self._latch_exit(True)

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_positions(self):
        """Return the open positions owned by this strategy and instrument."""
        return self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )

    def _open_quantity(self) -> float:
        return sum(position.quantity.as_double() for position in self._open_positions())

    def _position_average_price(self) -> float | None:
        positions = self._open_positions()
        if not positions:
            return None
        quantity = sum(position.quantity.as_double() for position in positions)
        if quantity <= 0.0:
            return None
        return sum(
            float(position.avg_px_open) * position.quantity.as_double()
            for position in positions
        ) / quantity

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

    def _submit_market(self, side: SignalSide, raw_quantity: float, *, reduce_only: bool) -> None:
        """Submit a reduce-only exit after applying instrument quantity precision."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Order quantity violates instrument precision")
            return
        order_side = OrderSide.BUY if side == 1 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
            reduce_only=reduce_only,
        )
        self.submit_order(order)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.rsi.reset()
        self.adx.reset()
        self.pivots.reset()
        self._previous_macd = None
        self._previous_signal = None
        self._tracked_side = 0
        self._entry_price = None
        self._first_target_taken = False

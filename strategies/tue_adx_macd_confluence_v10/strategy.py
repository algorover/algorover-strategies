from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tue-adx-macd-confluence-v10"


PositionSide = Literal[-1, 0, 1]


class WilderRma:
    """Pine-compatible Wilder average seeded with a simple average."""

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


class SourceAdx:
    """Calculate Pine DMI values with independent DI and ADX periods."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.plus: float | None = None
        self.minus: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        smoothed_tr = self._tr.update(true_range)

        if self._previous_high is not None and self._previous_low is not None:
            up = high - self._previous_high
            down = self._previous_low - low
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if smoothed_tr and plus_rma is not None and minus_rma is not None:
                self.plus = 100.0 * plus_rma / smoothed_tr
                self.minus = 100.0 * minus_rma / smoothed_tr
                total = self.plus + self.minus
                dx = 100.0 * abs(self.plus - self.minus) / (total if total else 1.0)
                self.value = self._adx.update(dx)

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.plus = None
        self.minus = None
        self.value = None


class SourceEma:
    """Calculate Pine EMA using the first source value as the initial seed."""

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


class SourceMacd:
    """Calculate Pine MACD line and signal line from close prices."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self._fast = SourceEma(fast_period)
        self._slow = SourceEma(slow_period)
        self._signal = SourceEma(signal_period)
        self.line: float | None = None
        self.signal: float | None = None

    @property
    def initialized(self) -> bool:
        return self.line is not None and self.signal is not None

    def update(self, close: float) -> None:
        self.line = self._fast.update(close) - self._slow.update(close)
        self.signal = self._signal.update(self.line)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = None
        self.signal = None


def confluence_direction(
    *,
    di_plus: float,
    di_minus: float,
    macd_line: float,
    signal_line: float,
) -> PositionSide:
    """Return the strict source confluence direction, or zero on a tie."""
    if di_plus > di_minus and macd_line > signal_line:
        return 1
    if di_minus > di_plus and signal_line > macd_line:
        return -1
    return 0


def next_trade_state(previous: PositionSide, direction: PositionSide) -> PositionSide:
    """Preserve the prior Pine trade state when neither confluence is active."""
    return previous if direction == 0 else direction


class TueAdxMacdConfluenceV10Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 368715."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 10
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0768
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1


class TueAdxMacdConfluenceV10Strategy(Strategy):
    """Reverse a net position when the ADX and MACD confluence changes side.

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap (replacing the fixed 1-unit order). A reversal closes reduce-only
    first and opens the new side once flat with nothing pending. ``stop_loss_pct`` (not in
    the source) exits from the actual average fill on completed bars with an exit latch.
    """

    def __init__(self, config: TueAdxMacdConfluenceV10Config) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.adx = SourceAdx(config.adx_length, config.adx_smoothing)
        self.macd = SourceMacd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self._trade_state: PositionSide = 0
        self._orders_started = False
        self._exit_pending = False
        self._deferred_entry = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if allow_orders and self._risk_exit_active(bar):
            # Keep the source state in sync; no entry while the exit latch runs.
            self._process_bar(bar, allow_orders=False)
            return
        self._process_bar(bar, allow_orders=allow_orders)

    def _risk_exit_active(self, bar: Bar) -> bool:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        self.adx.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self.macd.update(bar.close.as_double())
        # The source computes ADX but its signal only consumes the two DI values.
        if self.adx.plus is None or self.adx.minus is None or not self.macd.initialized:
            return
        assert self.adx.plus is not None
        assert self.adx.minus is not None
        assert self.macd.line is not None
        assert self.macd.signal is not None
        direction = confluence_direction(
            di_plus=self.adx.plus,
            di_minus=self.adx.minus,
            macd_line=self.macd.line,
            signal_line=self.macd.signal,
        )
        next_state = next_trade_state(self._trade_state, direction)
        changed = next_state != self._trade_state
        self._trade_state = next_state
        if allow_orders:
            if changed or not self._orders_started:
                self._submit_market_target(next_state, bar.close.as_double())
            self._orders_started = True

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        """Open the target side; a reversal closes reduce-only first and opens once flat."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if current_side != 0:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.adx.reset()
        self.macd.reset()
        self._trade_state = 0
        self._orders_started = False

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-supertrend-with-ema-and-adx"


class WilderAverage:
    """Calculate Pine-style RMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineSupertrend:
    """Reproduce `ta.supertrend`, including Pine's direction sign convention."""

    def __init__(self, factor: float, atr_period: int) -> None:
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.factor = factor
        self.atr = WilderAverage(atr_period)
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.previous_direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        """Return 1 for downtrend, -1 for uptrend, or None during ATR warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        atr = self.atr.update(true_range)
        if atr is None:
            self.previous_close = close
            return None

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        if self.previous_upper is not None and self.previous_lower is not None:
            if not (upper < self.previous_upper or self.previous_close > self.previous_upper):
                upper = self.previous_upper
            if not (lower > self.previous_lower or self.previous_close < self.previous_lower):
                lower = self.previous_lower

        if self.previous_direction is None:
            direction = 1
        elif self.previous_direction == 1:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1

        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        self.previous_direction = direction
        return direction


class PineEma:
    """Calculate Pine EMA from the first available close."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("EMA length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, close: float) -> float:
        self.value = close if self.value is None else self.alpha * close + (1.0 - self.alpha) * self.value
        return self.value


class PineDmi:
    """Calculate Pine DMI and ADX with independent DI and ADX smoothing lengths."""

    def __init__(self, di_length: int, adx_length: int) -> None:
        self.tr = WilderAverage(di_length)
        self.plus_dm = WilderAverage(di_length)
        self.minus_dm = WilderAverage(di_length)
        self.adx = WilderAverage(adx_length)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_high is None or self.previous_low is None or self.previous_close is None:
            true_range = high - low
            plus = None
            minus = None
        else:
            up = high - self.previous_high
            down = self.previous_low - low
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            plus = up if up > down and up > 0.0 else 0.0
            minus = down if down > up and down > 0.0 else 0.0
        average_tr = self.tr.update(true_range)
        average_plus = None if plus is None else self.plus_dm.update(plus)
        average_minus = None if minus is None else self.minus_dm.update(minus)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if average_tr is None or average_plus is None or average_minus is None or average_tr == 0.0:
            return None
        plus_di = 100.0 * average_plus / average_tr
        minus_di = 100.0 * average_minus / average_tr
        total = plus_di + minus_di
        dx = 0.0 if total == 0.0 else 100.0 * abs(plus_di - minus_di) / total
        return self.adx.update(dx)


def entry_signal(
    directions: tuple[int | None, int | None, int | None],
    close: float,
    ema: float,
    adx: float | None,
    adx_threshold: float,
    use_adx_ema_filter: bool,
) -> str | None:
    """Return the source entry side after all three Supertrends and optional filters agree."""
    if any(direction is None for direction in directions):
        return None
    direction_sum = sum(direction for direction in directions if direction is not None)
    if direction_sum == -3:
        if not use_adx_ema_filter or (adx is not None and adx > adx_threshold and close > ema):
            return "LONG"
    elif direction_sum == 3:
        if not use_adx_ema_filter or (adx is not None and adx > adx_threshold and close < ema):
            return "SHORT"
    return None


class ReentryGate:
    """Preserve the source boolean gate used when same-side re-entry is disabled."""

    def __init__(self) -> None:
        self.long_regime = False

    def allow(self, signal: str | None, allow_reentry: bool) -> str | None:
        if signal == "LONG" and (allow_reentry or not self.long_regime):
            self.long_regime = True
            return signal
        if signal == "SHORT" and (allow_reentry or self.long_regime):
            self.long_regime = False
            return signal
        return None


class TripleSupertrendWithEmaAndAdxStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 361880 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_factor_1: PositiveFloat = 1.0
    supertrend_period_1: PositiveInt = 10
    supertrend_factor_2: PositiveFloat = 2.0
    supertrend_period_2: PositiveInt = 15
    supertrend_factor_3: PositiveFloat = 3.0
    supertrend_period_3: PositiveInt = 20
    ema_length: PositiveInt = 200
    adx_length: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    use_adx_ema_filter: bool = False
    allow_reentry: bool = True
    warmup_days: PositiveInt = 17
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.5e-05


class TripleSupertrendWithEmaAndAdxStrategy(Strategy):
    """Triple-Supertrend strategy migrated from FMZ 361880 on two-hour bars.

    Strategy Refactor V3 (2026-09-26): the source fixed quantity of 1 contract maps to
    ``order_fraction`` at the real median SOLUSDT daily close 75.13 (2026-05-22..2026-08-20)
    and venue leverage 10, sized through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. The source doubled-quantity reversal becomes a
    reduce-only close first; the new side opens only in ``on_position_closed`` once the
    account is flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: TripleSupertrendWithEmaAndAdxStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrends = (
            PineSupertrend(config.supertrend_factor_1, config.supertrend_period_1),
            PineSupertrend(config.supertrend_factor_2, config.supertrend_period_2),
            PineSupertrend(config.supertrend_factor_3, config.supertrend_period_3),
        )
        self.ema = PineEma(config.ema_length)
        self.dmi = PineDmi(config.di_length, config.adx_length)
        self.reentry_gate = ReentryGate()
        self.previous_primary_direction: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data)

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
        if signals is None or self._has_pending():
            return
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if in_position:
                # Close reduce-only first; the new side opens only once actually flat.
                self._deferred_entry = (side, close)
                self.close_all_positions(iid, reduce_only=True)
                return
            self._enter(side, close)
            return
        if (is_long and signals["exit_long"]) or (is_short and signals["exit_short"]):
            self.close_all_positions(iid, reduce_only=True)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._process_bar(bar)
        if bar.ts_event < self.config.trade_start_ns:
            return None
        return signals

    def _process_bar(self, bar: Bar) -> dict[str, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        directions = tuple(indicator.update(high, low, close) for indicator in self.supertrends)
        ema = self.ema.update(close)
        adx = self.dmi.update(high, low, close)
        primary_direction = directions[0]
        exit_long = primary_direction == 1 and self.previous_primary_direction == -1
        exit_short = primary_direction == -1 and self.previous_primary_direction == 1
        if primary_direction is not None:
            self.previous_primary_direction = primary_direction
        raw_signal = entry_signal(
            directions,
            close,
            ema,
            adx,
            self.config.adx_threshold,
            self.config.use_adx_ema_filter,
        )
        signal = self.reentry_gate.allow(raw_signal, self.config.allow_reentry)
        return {
            "long": signal == "LONG",
            "short": signal == "SHORT",
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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
        if quantity is not None:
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

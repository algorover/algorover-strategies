from __future__ import annotations

from datetime import timedelta
from typing import Literal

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


STRATEGY_SLUG = "onetrend-lite-ema"


TrendZone = Literal[-1, 0, 1]


class PineEma:
    """Calculate a Pine-compatible EMA seeded by the first finite value."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderRma:
    """Calculate Pine-style RMA values with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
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
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class PineAtr:
    """Calculate Pine ATR, including the first bar's high-low range."""

    def __init__(self, length: int) -> None:
        self._average = WilderRma(length)
        self.value: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self.value = self._average.update(true_range)
        return self.value

    def reset(self) -> None:
        self._average.reset()
        self.value = None
        self._previous_close = None


class SourceAdx:
    """Reproduce the source directional movement and two-stage ADX smoothing."""

    def __init__(self, length: int) -> None:
        self._true_range = WilderRma(length)
        self._plus_dm = WilderRma(length)
        self._minus_dm = WilderRma(length)
        self._adx = WilderRma(length)
        self.value: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the current ADX, or None while either RMA stage is warming."""
        if self._previous_close is None:
            self._remember(high, low, close)
            return None
        assert self._previous_high is not None
        assert self._previous_low is not None
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        up = high - self._previous_high
        down = self._previous_low - low
        smoothed_range = self._true_range.update(true_range)
        smoothed_plus = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
        smoothed_minus = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
        self._remember(high, low, close)
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None
        if smoothed_range == 0.0:
            dx = 0.0
        else:
            plus_di = 100.0 * smoothed_plus / smoothed_range
            minus_di = 100.0 * smoothed_minus / smoothed_range
            denominator = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / denominator if denominator else 0.0
        self.value = self._adx.update(dx)
        return self.value

    def _remember(self, high: float, low: float, close: float) -> None:
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._true_range.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self.value = None
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None


def trend_zone(
    ema_fast: float,
    ema_slow: float,
    atr: float,
    adx: float,
    adx_threshold: float,
    atr_multiplier_strong: float,
    atr_multiplier_weak: float,
) -> TrendZone:
    """Return 1 for the source bull zone, -1 for bear, and 0 for neutral."""
    multiplier = atr_multiplier_strong if adx > adx_threshold else atr_multiplier_weak
    difference = ema_fast - ema_slow
    threshold = multiplier * atr
    if difference > threshold:
        return 1
    if difference < -threshold:
        return -1
    return 0


class OneTrendLiteEmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 489311."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 30
    ema_slow_period: PositiveInt = 60
    atr_period: PositiveInt = 60
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    atr_multiplier_strong: PositiveFloat = 0.3
    atr_multiplier_weak: PositiveFloat = 0.1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0093


class OneTrendLiteEmaStrategy(Strategy):
    """Long-only EMA trend strategy with an ADX-adaptive ATR threshold.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1 HYPE ``quantity``). The source exits only on the bear zone, so ``stop_loss_pct``
    closes the long when a completed bar low breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position
    record, or an unexpected short, is closed. Risk exits latch until flat with nothing
    pending.
    """

    def __init__(self, config: OneTrendLiteEmaStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.ema_fast = PineEma(config.ema_fast_period)
        self.ema_slow = PineEma(config.ema_slow_period)
        self.atr = PineAtr(config.atr_period)
        self.adx = SourceAdx(config.adx_period)
        self._exit_pending = False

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
            self._process_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        zone = self._process_bar(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        # Long-only: an unexpected short is closed rather than held.
        risk_hit = is_short or (is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if zone is None or not allow_orders or self._has_inflight_orders():
            return
        if zone == 1 and not is_long:
            if not self._has_pending():
                self._submit_long_entry(bar.close.as_double())
        elif zone == -1 and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _process_bar(self, bar: Bar) -> TrendZone | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ema_fast = self.ema_fast.update(close)
        ema_slow = self.ema_slow.update(close)
        atr = self.atr.update(high, low, close)
        adx = self.adx.update(high, low, close)
        if atr is None or adx is None:
            return None
        return trend_zone(
            ema_fast,
            ema_slow,
            atr,
            adx,
            float(self.config.adx_threshold),
            float(self.config.atr_multiplier_strong),
            float(self.config.atr_multiplier_weak),
        )

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def _submit_long_entry(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema_fast.reset()
        self.ema_slow.reset()
        self.atr.reset()
        self.adx.reset()
        self._exit_pending = False

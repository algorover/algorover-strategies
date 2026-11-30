from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]
STRATEGY_SLUG = "scalping-ema-adx-rsi-with-buy-sell"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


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


class SourceEma:
    """Calculate Pine's EMA using the first source value as its seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self.value = None


class SourceRsi:
    """Calculate Pine RSI from Wilder-smoothed close changes."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self._gains = WilderRma(period)
        self._losses = WilderRma(period)
        self._previous: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return
        change = close - self._previous
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is not None and average_loss is not None:
            if average_loss == 0.0:
                self.value = 100.0
            elif average_gain == 0.0:
                self.value = 0.0
            else:
                relative_strength = average_gain / average_loss
                self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        self._previous = close

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous = None
        self.value = None


class SourceAdx:
    """Calculate the source ADX with independent DI and smoothing periods."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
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
                plus = 100.0 * plus_rma / smoothed_tr
                minus = 100.0 * minus_rma / smoothed_tr
                total = plus + minus
                dx = 100.0 * abs(plus - minus) / (total if total else 1.0)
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
        self.value = None


def source_signal(
    *,
    low: float,
    high: float,
    close: float,
    previous_high: float,
    previous_low: float,
    ema: float,
    recent_rsi: tuple[float, ...],
    rsi_overbought: float,
    rsi_oversold: float,
    adx: float,
    adx_limit: float,
    enable_ema_rule: bool,
) -> PositionSide:
    """Return 1 for long, -1 for short, or 0 for no source signal."""
    oversold_recently = any(value <= rsi_oversold for value in recent_rsi)
    overbought_recently = any(value >= rsi_overbought for value in recent_rsi)
    long_ma_ready = not enable_ema_rule or low > ema
    short_ma_ready = not enable_ema_rule or high < ema
    if long_ma_ready and oversold_recently and adx > adx_limit and close > previous_high:
        return 1
    if short_ma_ready and overbought_recently and adx > adx_limit and close < previous_low:
        return -1
    return 0


class ScalpingEmaAdxRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 365898."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 50
    rsi_length: PositiveInt = 3
    rsi_overbought: float = 80.0
    rsi_oversold: float = 20.0
    adx_smoothing: PositiveInt = 5
    di_length: PositiveInt = 5
    adx_limit: float = 30.0
    enable_ema_rule: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.8e-05


class ScalpingEmaAdxRsiStrategy(Strategy):
    """Trade source long and short alerts on completed five-minute bars.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 1-unit quantity is a
    managed ``order_fraction`` of ``initial_capital x leverage`` sized through the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite signal
    first closes the open position reduce-only and opens the new side only from
    ``on_position_closed`` once flat with nothing pending (the former combined reversing
    order is gone). Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it (or a position without an average entry, e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat, with no entry on
    that path.
    """

    def __init__(self, config: ScalpingEmaAdxRsiConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        self.ema = SourceEma(config.ma_length)
        self.rsi = SourceRsi(config.rsi_length)
        self.adx = SourceAdx(config.di_length, config.adx_smoothing)
        self._recent_rsi: deque[float] = deque(maxlen=3)
        self._previous_high: float | None = None
        self._previous_low: float | None = None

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
        self.ema.update(close)
        self.rsi.update(close)
        self.adx.update(high, low, close)
        if self.rsi.value is not None:
            self._recent_rsi.append(self.rsi.value)

        ready = (
            self._previous_high is not None
            and self._previous_low is not None
            and self.ema.value is not None
            and self.adx.value is not None
            and len(self._recent_rsi) == 3
        )
        if allow_orders:
            # A deferred flip entry belongs to the bar that produced it only.
            self._deferred_entry = None
            side = self._current_side()
            if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
                if self._latch_exit(side != 0):
                    allow_orders = False
        if allow_orders and ready:
            assert self._previous_high is not None
            assert self._previous_low is not None
            assert self.ema.value is not None
            assert self.adx.value is not None
            target = source_signal(
                low=low,
                high=high,
                close=close,
                previous_high=self._previous_high,
                previous_low=self._previous_low,
                ema=self.ema.value,
                recent_rsi=tuple(self._recent_rsi),
                rsi_overbought=self.config.rsi_overbought,
                rsi_oversold=self.config.rsi_oversold,
                adx=self.adx.value,
                adx_limit=self.config.adx_limit,
                enable_ema_rule=self.config.enable_ema_rule,
            )
            if target != 0 and not self._has_pending():
                self._submit_target(target, close)

        self._previous_high = high
        self._previous_low = low

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: int, price: float) -> None:
        """Move to a net target without pyramiding.

        An opposite position is closed reduce-only first; the new side opens only from
        ``on_position_closed`` once actually flat with no pending orders.
        """
        current_side = self._current_side()
        if target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._deferred_entry is not None or self._has_pending():
            return
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open(target, price)

    def _open(self, target: int, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.rsi.reset()
        self.adx.reset()
        self._recent_rsi.clear()
        self._previous_high = None
        self._previous_low = None
        self._exit_pending = False
        self._deferred_entry = None

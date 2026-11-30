from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "supertrend-rsi-adx-long"


class _PineSupertrend:
    """Pine v5 ``ta.supertrend`` direction (-1 uptrend, 1 downtrend)."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        basic_upper = middle + self.factor * self.atr
        basic_lower = middle - self.factor * self.atr
        if self.supertrend is None:
            self.upper_band = basic_upper
            self.lower_band = basic_lower
            self.supertrend = basic_upper
            self.direction = 1
            return self.direction

        assert self.upper_band is not None
        assert self.lower_band is not None
        assert previous_close is not None
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        previous_supertrend = self.supertrend
        self.lower_band = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        self.upper_band = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        if previous_supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        return self.direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


class _PineRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _PineAdxSig:
    """Pine ``adx(dilen, adxlen)`` from FMZ 3165 source."""

    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr_rma = _PineRma(dilen)
        self._plus_rma = _PineRma(dilen)
        self._minus_rma = _PineRma(dilen)
        self._adx_rma = _PineRma(adxlen)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        truerange = self._tr_rma.update(tr)
        plus = self._plus_rma.update(plus_dm)
        minus = self._minus_rma.update(minus_dm)
        if truerange is None or plus is None or minus is None:
            return
        plus_di = 100.0 * plus / truerange if truerange != 0.0 else 0.0
        minus_di = 100.0 * minus / truerange if truerange != 0.0 else 0.0
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx_rma.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._adx_rma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class SupertrendRsiAdxLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_factor: PositiveFloat = 3.0
    adx_di_length: PositiveInt = 7
    adx_smooth_length: PositiveInt = 7
    adx_threshold: PositiveFloat = 20.0
    rsi_slow_period: PositiveInt = 21
    rsi_fast_period: PositiveInt = 3
    rsi_mid_period: PositiveInt = 28
    rsi_slow_max: PositiveFloat = 66.0
    rsi_fast_min: PositiveFloat = 80.0
    rsi_mid_min: PositiveFloat = 49.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendRsiAdxLong(Strategy):
    """Long-only Pine v5 Supertrend flip with RSI and ADX filters.

    FMZ index 3165 (基于双均线追踪策略Dual-Moving-Average-Tracking-Strategy.md).
    Executable Pine uses ``ta.supertrend`` direction change (not MA crosses):
    ``ta.change(direction) < 0`` enters long when RSI(21)<66, RSI(3)>80,
    RSI(28)>49, and custom ADX>20; ``ta.change(direction) > 0`` closes.
    Narrative dual-MA prose is not in the order logic. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    2026-08-13: Pine ``ta.rsi`` uses Wilder smoothing — set ``ma_type=WILDER``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar's
    low breaches the percentage from the actual average entry price (rebuilt from the cache
    after a restart), then latches (cancel open orders, keep closing) until flat with nothing
    pending. The Nautilus RSI values are on a 0-1 scale while the RSI thresholds are 0-100;
    this port keeps those comparisons unchanged (owner decision), so the default
    ``rsi_fast_min`` 80 gate never passes and the preset cannot open positions.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: SupertrendRsiAdxLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.atr_factor))
        self._adx = _PineAdxSig(int(config.adx_di_length), int(config.adx_smooth_length))
        wilder = MovingAverageType.WILDER
        self._rsi_slow = RelativeStrengthIndex(int(config.rsi_slow_period), ma_type=wilder)
        self._rsi_fast = RelativeStrengthIndex(int(config.rsi_fast_period), ma_type=wilder)
        self._rsi_mid = RelativeStrengthIndex(int(config.rsi_mid_period), ma_type=wilder)
        self._prev_direction: int | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
        if direction is None or self._has_pending():
            return
        prev_dir = self._prev_direction
        self._prev_direction = direction
        if prev_dir is None:
            return
        if not self._rsi_slow.initialized or not self._rsi_fast.initialized or not self._rsi_mid.initialized:
            return
        if not self._adx.initialized:
            return

        direction_change = direction - prev_dir
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and direction_change > 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (
            not is_long
            and direction_change < 0
            and float(self._rsi_slow.value) < float(self.config.rsi_slow_max)
            and float(self._rsi_fast.value) > float(self.config.rsi_fast_min)
            and float(self._rsi_mid.value) > float(self.config.rsi_mid_min)
            and self._adx.adx > float(self.config.adx_threshold)
        ):
            self._enter(bar.close.as_double())

    def _update(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._adx.update(high, low, close)
        self._rsi_slow.update_raw(close)
        self._rsi_fast.update_raw(close)
        self._rsi_mid.update_raw(close)
        return self._supertrend.update(high, low, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._position_avg()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend.reset()
        self._adx.reset()
        self._rsi_slow.reset()
        self._rsi_fast.reset()
        self._rsi_mid.reset()
        self._prev_direction = None

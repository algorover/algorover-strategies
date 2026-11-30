from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fractal-support-atr-hypothesis-long"


class FractalSupportAtrHypothesisLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rel_volume_length: PositiveInt = 6
    atr_trail_multiplier: PositiveFloat = 2.0
    atr_trail_length: PositiveInt = 14
    atr_fast_length: PositiveInt = 5
    atr_slow_length: PositiveInt = 50
    confidence_interval: str = "95%"
    first_level_r: PositiveFloat = 1.0
    second_level_r: PositiveFloat = 2.0
    third_level_r: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class FractalSupportAtrHypothesisLong(Strategy):
    """Long-only fractal support with ATR hypothesis gate and R-multiple exits.

    FMZ index 3392 (Reversal-Trading-Strategy-Based-on-Generalized-Support-Resistance.md).
    Executable Pine (Fractal Strat): enter long when ``close >= fractal_support`` and
    ATR fast/slow left-tail hypothesis rejects equality; ATR trailing stop from ``low``;
    scale out in thirds at 1R/2R/3R. Pine ``pcnt_alloc=5%`` replaced by the
    managed ``order_fraction=0.3``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one long position sized once per entry by the
    shared capital-fraction decision against the Runtime exposure snapshot.
    The ATR trailing stop is checked on every completed bar, including while a
    scale-out order is working; it cancels orders and latches reduce-only
    closes until actually flat. A position found without recorded stop state
    (restart) rebuilds the stop from ``avg_px_open`` minus the ATR distance, or
    is closed reduce-only when the ATR is not ready.
    """

    def __init__(self, config: FractalSupportAtrHypothesisLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr_trail = AverageTrueRange(int(config.atr_trail_length))
        self._atr_fast = AverageTrueRange(int(config.atr_fast_length))
        self._atr_slow = AverageTrueRange(int(config.atr_slow_length))
        self._tr_window: deque[float] = deque(maxlen=int(config.atr_fast_length))
        self._volume_ma = SimpleMovingAverage(int(config.rel_volume_length))
        self._highs: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=8)
        self._volumes: deque[float] = deque(maxlen=8)
        self._vol_ma_hist: deque[float | None] = deque(maxlen=8)
        self._fractal_support = 0.0
        self._stop_price = 0.0
        self._initial_entry = 0.0
        self._risk_amt = 0.0
        self._entry_qty = 0.0
        self._tp_taken = 0
        self._prev_bar_close: float | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or is_short:
            self._run_exit_latch(is_long, is_short)
            return

        close = bar.close.as_double()
        low = bar.low.as_double()

        if is_long:
            if self._stop_price <= 0.0 and not self._rebuild_stop_from_fill():
                # No recorded stop and no ATR distance: fail closed.
                self._run_exit_latch(is_long, is_short)
                return
            if signals is not None:
                atr_trail = float(self._atr_trail.value) * float(self.config.atr_trail_multiplier)
                self._stop_price = max(self._stop_price, low - atr_trail)
            if close <= self._stop_price:
                self._run_exit_latch(is_long, is_short)
                self._reset_trade_state()
                return
            if signals is None or self._has_pending():
                return
            self._maybe_scale_out(close)
            return

        if signals is None or self._has_pending():
            return
        if signals["enter"]:
            qty = self._qty(close)
            if qty is None:
                return
            self._entry_qty = float(qty)
            self._initial_entry = close
            self._risk_amt = float(self._atr_trail.value) * float(self.config.atr_trail_multiplier)
            self._stop_price = low - self._risk_amt
            self._tp_taken = 0
            self._enter(qty)

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_stop_from_fill(self) -> bool:
        """Rebuild the trade state from the actual average fill after a restart."""
        positions = self._open_positions()
        if not positions or not self._atr_trail.initialized:
            return False
        average = max(float(p.avg_px_open) for p in positions)
        risk = float(self._atr_trail.value) * float(self.config.atr_trail_multiplier)
        if average <= 0.0 or risk <= 0.0:
            return False
        self._initial_entry = average
        self._risk_amt = risk
        self._stop_price = average - risk
        self._entry_qty = sum(float(p.quantity) for p in positions)
        self._tp_taken = 0
        return True

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        if not self._open_positions():
            self._reset_trade_state()

    def _maybe_scale_out(self, close: float) -> None:
        if self._entry_qty <= 0.0 or self._risk_amt <= 0.0:
            return
        partial = self._entry_qty / 3.0
        if partial <= 0.0:
            return
        targets = (
            (float(self.config.third_level_r), 2),
            (float(self.config.second_level_r), 1),
            (float(self.config.first_level_r), 0),
        )
        for level_r, required_taken in targets:
            target = self._initial_entry + level_r * self._risk_amt
            if self._tp_taken == required_taken and close >= target:
                self._close_partial(partial)
                self._tp_taken += 1
                break

    def _close_partial(self, raw_qty: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        pos = positions[0]
        try:
            qty = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        if float(qty) <= 0.0 or float(qty) >= float(pos.quantity):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_trade_state()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _critical_value(self) -> float:
        mapping = {"90%": 1.645, "95%": 1.96, "99%": 2.58}
        return mapping.get(self.config.confidence_interval, 1.96)

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = float(bar.volume) if bar.volume is not None else 0.0

        prev_close = self._prev_bar_close if self._prev_bar_close is not None else close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        self._tr_window.append(tr)
        self._atr_trail.update_raw(high, low, close)
        self._atr_fast.update_raw(high, low, close)
        self._atr_slow.update_raw(high, low, close)
        self._volume_ma.update_raw(volume)

        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._prev_bar_close = close
        vol_ma = float(self._volume_ma.value) if self._volume_ma.initialized else None
        self._vol_ma_hist.append(vol_ma)

        if len(self._highs) >= 6 and len(self._vol_ma_hist) >= 4:
            lows = list(self._lows)
            vols = list(self._volumes)
            vma = list(self._vol_ma_hist)
            down = (
                lows[-4] < lows[-5]
                and lows[-5] < lows[-6]
                and lows[-3] > lows[-4]
                and lows[-2] > lows[-3]
                and vma[-4] is not None
                and vols[-4] > vma[-4]
            )
            if down:
                self._fractal_support = lows[-4]

        if not (
            self._atr_trail.initialized
            and self._atr_fast.initialized
            and self._atr_slow.initialized
            and len(self._tr_window) == int(self.config.atr_fast_length)
        ):
            return None

        std_error = 0.0
        if len(self._tr_window) >= 2:
            mean_tr = sum(self._tr_window) / len(self._tr_window)
            var = sum((x - mean_tr) ** 2 for x in self._tr_window) / len(self._tr_window)
            std_error = math.sqrt(var) / math.sqrt(len(self._tr_window))
        test_stat = 0.0
        if std_error > 0.0:
            test_stat = (float(self._atr_fast.value) - float(self._atr_slow.value)) / std_error
        reject_left = test_stat < -self._critical_value()
        enter = (
            trade
            and self._fractal_support > 0.0
            and close >= self._fractal_support
            and reject_left
        )
        if not trade:
            return None
        return {"enter": enter}

    def _reset_trade_state(self) -> None:
        self._initial_entry = 0.0
        self._risk_amt = 0.0
        self._entry_qty = 0.0
        self._tp_taken = 0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, quantity: Quantity) -> None:
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float) -> Quantity | None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr_trail.reset()
        self._atr_fast.reset()
        self._atr_slow.reset()
        self._tr_window.clear()
        self._volume_ma.reset()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._vol_ma_hist.clear()
        self._fractal_support = 0.0
        self._reset_trade_state()
        self._prev_bar_close = None
        self._exit_pending = False

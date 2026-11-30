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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vol-ma-macd-pyramid-trail"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self.fast = ExponentialMovingAverage(fast)
        self.slow = ExponentialMovingAverage(slow)
        self.signal = ExponentialMovingAverage(signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update(self, close: float) -> tuple[float, float] | None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return None
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)
        if not self.signal.initialized:
            return None
        return self.line, float(self.signal.value)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class VolMaMacdPyramidTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_length: PositiveInt = 9
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    obv_ma_length: PositiveInt = 10
    volume_ma_length: PositiveInt = 10
    max_pyramid_positions: PositiveInt = 3
    pyramid_factor: PositiveFloat = 0.5
    atr_sl_mult: PositiveFloat = 1.5
    atr_tp_mult: PositiveFloat = 3.0
    trail_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class VolMaMacdPyramidTrail(Strategy):
    """MACD/OBV/RSI/volume-MA entries with pyramid adds and ATR trail.

    FMZ index 3411 (基于成交量均线的自适应金字塔动态止盈止损交易策略-Volume-MA-based-Adaptive-Pyramiding-Dynamic-Stop-Loss-and-Take-Profit-Trading-Strategy.md).
    Long on MACD cross up with OBV above SMA, RSI>50, volume above MA; short symmetric.
    Pyramid when price moves ``pyramid_factor`` from average entry. Executable Pine
    ``strategy.exit`` uses ATR trailing stop only (SL/TP plot vars are not wired to
    exit). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-14: removed unused fixed ATR TP/SL bracket exits.

    Changelog 2026-09-26: Strategy Refactor V3. Leg ``k`` (0-based, at most
    ``max_pyramid_positions``) is one managed capital-fraction order of
    ``order_fraction x (max - k) / max`` of initial capital x leverage (legacy
    leg_notional_fraction 0.1 of frozen cycle balance), sized against the Runtime
    exposure snapshot; ``order_fraction x (max + 1) / 2`` (the sum of all legs) must
    fit the envelope. A reversal closes reduce-only first and opens the new side only
    once flat with nothing pending (``on_position_closed``). A trail-stop breach
    latches reduce-only closes until flat; after a restart the trail stop is rebuilt
    from ``avg_px_open`` and the current ATR.
    """

    def __init__(self, config: VolMaMacdPyramidTrailConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.trail_atr_mult < 0.1:
            raise ValueError("trail_atr_mult must be at least 0.1")
        legs_total = float(config.order_fraction) * (int(config.max_pyramid_positions) + 1) / 2.0
        if legs_total > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x (max_pyramid_positions + 1) / 2 exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._atr = AverageTrueRange(int(config.atr_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._obv_ma = SimpleMovingAverage(int(config.obv_ma_length))
        self._vol_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._obv = 0.0
        self._prev_close: float | None = None
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._legs = 0
        self._stop_price = 0.0
        self._trail_distance = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if is_long or is_short:
            if self._stop_price <= 0.0 and not self._restore_stop(is_long):
                stop_hit = True  # restart without a rebuildable stop: do not hold unprotected
            else:
                self._update_trail(close, is_long)
                if is_long:
                    stop_hit = self._stop_price > 0.0 and low <= self._stop_price
                else:
                    stop_hit = self._stop_price > 0.0 and high >= self._stop_price
            if stop_hit:
                self._clear_cycle()
                self._latch_exit(True)
                return

        if signals is None:
            if is_long or is_short:
                self._maybe_pyramid(close, is_long, is_short)
            return

        long_entry, short_entry = signals
        if long_entry:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._open(OrderSide.BUY, close)
            else:
                self._maybe_pyramid(close, True, False)
        elif short_entry:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._open(OrderSide.SELL, close)
            else:
                self._maybe_pyramid(close, False, True)

    def _reverse(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_cycle()
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open(self, side: OrderSide, close: float) -> None:
        self._clear_cycle()
        self._enter_leg(side, close)
        self._legs = 1
        self._set_trail_stop(close, side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _restore_stop(self, is_long: bool) -> bool:
        """Rebuild the trail stop from the actual average fill after a restart."""
        avg = self._avg_entry()
        if avg is None or avg <= 0.0 or not self._atr.initialized:
            return False
        if self._legs == 0:
            self._legs = 1
        self._set_trail_stop(avg, is_long)
        return self._trail_distance > 0.0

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            if close > prev_close:
                self._obv += volume
            elif close < prev_close:
                self._obv -= volume
        self._prev_close = close

        macd_vals = self._macd.update(close)
        self._atr.handle_bar(bar)
        self._rsi.handle_bar(bar)
        self._obv_ma.update_raw(self._obv)
        self._vol_ma.update_raw(volume)

        if (
            macd_vals is None
            or not self._atr.initialized
            or not self._rsi.initialized
            or not self._obv_ma.initialized
            or not self._vol_ma.initialized
        ):
            return None

        macd_line, signal_line = macd_vals
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd_line
        self._prev_signal = signal_line

        if not trade:
            return None

        obv_sma = float(self._obv_ma.value)
        vol_ma = float(self._vol_ma.value)
        rsi_val = float(self._rsi.value)
        long_cond = (
            crossed_over(prev_macd, prev_signal, macd_line, signal_line)
            and self._obv > obv_sma
            and rsi_val > 50.0
            and volume > vol_ma
        )
        short_cond = (
            crossed_under(prev_macd, prev_signal, macd_line, signal_line)
            and self._obv < obv_sma
            and rsi_val < 50.0
            and volume > vol_ma
        )
        return long_cond, short_cond

    def _maybe_pyramid(self, close: float, is_long: bool, is_short: bool) -> None:
        if self._legs >= int(self.config.max_pyramid_positions):
            return
        avg = self._avg_entry()
        if avg is None or avg <= 0.0:
            return
        factor = float(self.config.pyramid_factor)
        if is_long and close > avg * (1.0 + factor):
            self._enter_leg(OrderSide.BUY, close)
            self._legs += 1
        elif is_short and close < avg * (1.0 - factor):
            self._enter_leg(OrderSide.SELL, close)
            self._legs += 1

    def _set_trail_stop(self, close: float, is_long: bool) -> None:
        atr = float(self._atr.value)
        trail = atr * float(self.config.trail_atr_mult)
        self._trail_distance = trail
        if is_long:
            self._stop_price = close - trail
        else:
            self._stop_price = close + trail

    def _update_trail(self, close: float, is_long: bool) -> None:
        if self._trail_distance <= 0.0:
            return
        if is_long:
            candidate = close - self._trail_distance
            if self._stop_price <= 0.0 or candidate > self._stop_price:
                self._stop_price = candidate
        else:
            candidate = close + self._trail_distance
            if self._stop_price <= 0.0 or candidate < self._stop_price:
                self._stop_price = candidate

    def _clear_cycle(self) -> None:
        self._legs = 0
        self._stop_price = 0.0
        self._trail_distance = 0.0

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter_leg(self, side: OrderSide, price: float) -> None:
        max_legs = int(self.config.max_pyramid_positions)
        scale = max(max_legs - self._legs, 0) / max_legs
        if scale <= 0.0:
            return
        quantity = self._qty(price, scale)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Size one leg from the Runtime snapshot; never assume flat or read balance.

        ``size_multiplier`` is the source's bounded leg scale ``(max - legs) / max``.
        """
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
                strategy_size_multiplier=size_multiplier,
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
                "strategy_size_multiplier": size_multiplier,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd.reset()
        self._atr.reset()
        self._rsi.reset()
        self._obv_ma.reset()
        self._vol_ma.reset()
        self._obv = 0.0
        self._prev_close = None
        self._prev_macd = self._prev_signal = 0.0
        self._clear_cycle()
        self._exit_pending = False
        self._deferred_entry = None

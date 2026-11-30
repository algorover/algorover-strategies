from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-rsi-adx-atr-trail-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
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
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class SmaRsiAdxAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast_length: PositiveInt = 1
    sma_slow_length: PositiveInt = 13
    rsi_length: PositiveInt = 1
    adx_length: PositiveInt = 1
    adx_smoothing: PositiveInt = 1
    rsi_buy_level: PositiveFloat = 50.0
    rsi_sell_level: PositiveFloat = 50.0
    adx_min_trend: PositiveFloat = 20.0
    atr_length: PositiveInt = 1
    use_trailing_stop: bool = True
    trail_atr_mult: PositiveFloat = 2.0
    trail_step_atr_mult: PositiveFloat = 0.33
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaRsiAdxAtrTrailFlip(Strategy):
    """SMA cross with RSI and ADX filters plus ATR trailing stop flip.

    FMZ index 4292 (Multi-Indicator-Trend-Following-Strategy-SMA-Dual-Line-Crossover-with-RSI-and-ADX-Dynamic-Volatility-Optimization-System.md).
    Long on SMA fast crossing above slow with RSI above buy level and ADX above minimum;
    mirrored short on bearish cross. Trailing stop uses ATR multiples instead of Pine pip
    points. Source ``period: 4m`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``;
    bar-count lengths rescaled 4m→1h (×4/60): SMA 10/200→1/13, RSI/ADX/ATR 14→1.
    Pine ``trail_points`` 30/5 remapped to ``trail_atr_mult`` 2.0 / 0.33.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The ATR trail can be disabled, so the added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price. Stop and trail exits latch (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SmaRsiAdxAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.sma_fast_length >= config.sma_slow_length:
            raise ValueError("sma_fast_length must be less than sma_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._adx = _DmiAdx(int(config.adx_length), int(config.adx_smoothing))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position and self._stop_hit(high, low, is_long=is_long)
        )
        if not exit_now and self.config.use_trailing_stop and in_position:
            exit_now = self._trail_hit(high, low, is_long=is_long)
        # Indicators advance on every bar, including exit bars, as in the source.
        long_sig, short_sig = self._advance(bar, trade=True)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if long_sig is None or self._has_pending():
            return
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, high, low)
            else:
                self._open(OrderSide.BUY, close, high, low)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, high, low)
            else:
                self._open(OrderSide.SELL, close, high, low)

    def _trail_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        atr_val = float(self._atr.value) if self._atr.initialized else None
        if atr_val is None or atr_val <= 0.0:
            return False
        trail_dist = float(self.config.trail_atr_mult) * atr_val
        step = float(self.config.trail_step_atr_mult) * atr_val
        if is_long:
            self._trail_peak = max(self._trail_peak, high)
            new_stop = self._trail_peak - trail_dist
            if self._stop_price <= 0.0 or new_stop > self._stop_price + step:
                self._stop_price = new_stop
            return low <= self._stop_price
        self._trail_trough = min(self._trail_trough, low) if self._trail_trough > 0.0 else low
        new_stop = self._trail_trough + trail_dist
        if self._stop_price <= 0.0 or new_stop < self._stop_price - step:
            self._stop_price = new_stop
        return high >= self._stop_price

    def _open(self, side: OrderSide, price: float, high: float, low: float) -> None:
        self._clear_trail()
        if side == OrderSide.BUY:
            self._trail_peak = high
        else:
            self._trail_trough = low
        self._enter(side, price)

    def _flip(self, side: OrderSide, price: float, high: float, low: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, high, low)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, high, low)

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
        self._clear_trail()
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 to avoid float misses exactly at the boundary.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._adx.update(high, low, close)
        self._atr.handle_bar(bar)
        if not (
            self._sma_fast.initialized
            and self._sma_slow.initialized
            and self._rsi.initialized
            and self._adx.initialized
            and self._atr.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            if self._sma_fast.initialized and self._sma_slow.initialized:
                self._prev_fast = float(self._sma_fast.value)
                self._prev_slow = float(self._sma_slow.value)
            return None, None
        fast_val = float(self._sma_fast.value)
        slow_val = float(self._sma_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        long_sig = (
            _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            and rsi_val > float(self.config.rsi_buy_level)
            and self._adx.adx > float(self.config.adx_min_trend)
        )
        short_sig = (
            _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            and rsi_val < float(self.config.rsi_sell_level)
            and self._adx.adx > float(self.config.adx_min_trend)
        )
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _clear_trail(self) -> None:
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_fast = self._prev_slow = None
        self._clear_trail()
        self._exit_pending = False
        self._deferred_entry = None

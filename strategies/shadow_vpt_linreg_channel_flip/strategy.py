from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "shadow-vpt-linreg-channel-flip"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False

def _rolling_stdev(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(var)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _calc_slope(closes: list[float]) -> tuple[float, float, float]:
    length = len(closes)
    sum_x = 0.0
    sum_y = 0.0
    sum_x_sqr = 0.0
    sum_xy = 0.0
    for i in range(length):
        val = closes[length - 1 - i]
        per = float(i + 2)
        sum_x += per
        sum_y += val
        sum_x_sqr += per * per
        sum_xy += val * per
    denom = length * sum_x_sqr - sum_x * sum_x
    slope = (length * sum_xy - sum_x * sum_y) / denom if denom != 0.0 else 0.0
    average = sum_y / length
    intercept = average - slope * sum_x / length + slope
    return slope, average, intercept


class ShadowVptLinregChannelFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    shadow_window: PositiveInt = 28
    smooth_length: PositiveInt = 14
    ema_length: PositiveInt = 5040
    supertrend_multiplier: PositiveFloat = 1.0
    supertrend_period: PositiveInt = 10
    channel_multiplier: PositiveFloat = 2.0
    channel_length: PositiveInt = 150
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class ShadowVptLinregChannelFlip(Strategy):
    """Shadow/VPT linreg channel cross flips (SuperTrend plots only).

    FMZ index 4813 (Volatility-Price-Channel-Moving-Average-Trading-Strategy.md). Executable Pine
    builds a shadow-adjusted ``out`` series, EMA-smooths it (len 5040 on 1m with tf=720), and
    enters long on ``crossover(close, lower_channel)`` / short on ``crossunder(close, upper_channel)``
    where channels are linreg VWAP ± multiplier * stdev(close,150). SuperTrend/EMA open plots and
    ``buy``/``sell`` shapes are display-only. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    Managed capital-fraction sizing replaces Pine default sizing.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; flips close reduce-only first and
    open only once flat; an added ``stop_loss_pct`` from the average fill latches
    reduce-only closes.
    """

    def __init__(self, config: ShadowVptLinregChannelFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = int(config.shadow_window)
        channel = int(config.channel_length)
        smooth = int(config.smooth_length)
        self._cum_spreadvol = 0.0
        self._v_history: deque[float] = deque(maxlen=smooth)
        self._v_residual_history: deque[float] = deque(maxlen=window)
        self._hl_spread_history: deque[float] = deque(maxlen=window)
        self._close_history: deque[float] = deque(maxlen=channel)
        self._out_ema: float | None = None
        self._ema_alpha = 2.0 / (float(config.ema_length) + 1.0)
        self._atr = AverageTrueRange(int(config.supertrend_period))
        self._trend_up: float | None = None
        self._trend_down: float | None = None
        self._trend = 1
        self._prev_close: float | None = None
        self._prev_channel_lower: float | None = None
        self._prev_channel_upper: float | None = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and side != 1:
            self._reverse_to(1, side, close)
        elif short_sig and side != -1:
            self._reverse_to(-1, side, close)

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        hilow = (high - low) * 100.0
        openclose = (close - open_px) * 100.0
        spreadvol = 0.0 if hilow == 0.0 else openclose * (volume / hilow)
        self._cum_spreadvol += spreadvol
        v = self._cum_spreadvol
        self._v_history.append(v)
        smooth = sum(self._v_history) / len(self._v_history) if self._v_history else None
        residual = v - smooth if smooth is not None else None
        if residual is not None:
            self._v_residual_history.append(residual)
        self._hl_spread_history.append(high - low)

        long_sig = False
        short_sig = False
        channel_lower: float | None = None
        channel_upper: float | None = None

        if smooth is not None and len(self._v_residual_history) >= int(self.config.shadow_window):
            v_spread = _rolling_stdev(self._v_residual_history)
            price_spread = _rolling_stdev(self._hl_spread_history)
            if v_spread not in (None, 0.0) and price_spread is not None:
                shadow = (residual / v_spread) * price_spread if residual is not None else 0.0
                out = high + shadow if shadow > 0.0 else low + shadow
                self._out_ema = out if self._out_ema is None else (
                    self._ema_alpha * out + (1.0 - self._ema_alpha) * self._out_ema
                )

        self._atr.handle_bar(bar)
        if self._out_ema is not None and self._atr.initialized:
            vpt = self._out_ema
            atr = float(self._atr.value)
            mult = float(self.config.supertrend_multiplier)
            up_lev = vpt - mult * atr
            dn_lev = vpt + mult * atr
            prev_close = self._prev_close
            if self._trend_up is None or self._trend_down is None:
                self._trend_up = up_lev
                self._trend_down = dn_lev
            else:
                assert prev_close is not None
                self._trend_up = (
                    min(up_lev, self._trend_up) if prev_close > self._trend_up else up_lev
                )
                self._trend_down = (
                    max(dn_lev, self._trend_down) if prev_close < self._trend_down else dn_lev
                )
                if prev_close > self._trend_up:
                    self._trend = 1
                elif prev_close < self._trend_down:
                    self._trend = -1

        self._close_history.append(close)
        channel_len = int(self.config.channel_length)
        if len(self._close_history) >= channel_len:
            closes = list(self._close_history)
            slope, _avg, intercept = _calc_slope(closes)
            vwap1 = intercept + slope * channel_len
            close_stdev = _rolling_stdev(self._close_history)
            if close_stdev is not None:
                dev = float(self.config.channel_multiplier) * close_stdev
                channel_upper = vwap1 + dev
                channel_lower = vwap1 - dev
                if (
                    trade
                    and self._prev_close is not None
                    and self._prev_channel_lower is not None
                    and self._prev_channel_upper is not None
                ):
                    long_sig = _crossed_over(
                        self._prev_close,
                        self._prev_channel_lower,
                        close,
                        channel_lower,
                    )
                    short_sig = _crossed_under(
                        self._prev_close,
                        self._prev_channel_upper,
                        close,
                        channel_upper,
                    )

        if channel_lower is not None:
            self._prev_channel_lower = channel_lower
        if channel_upper is not None:
            self._prev_channel_upper = channel_upper
        self._prev_close = close
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._cum_spreadvol = 0.0
        self._v_history.clear()
        self._v_residual_history.clear()
        self._hl_spread_history.clear()
        self._close_history.clear()
        self._out_ema = None
        self._atr.reset()
        self._trend_up = None
        self._trend_down = None
        self._trend = 1
        self._prev_close = None
        self._prev_channel_lower = None
        self._prev_channel_upper = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None

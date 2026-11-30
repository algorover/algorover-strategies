from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor, sqrt

_STOP_LOSS_FLEXIBILITY = 50
_VOLATILITY_LOOKBACK = 50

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hma-dual-channel-peak-obv-bracket-flip"


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self._denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            return None
        return sum(i * v for i, v in enumerate(self._values, start=1)) / self._denominator

    def reset(self) -> None:
        self._values.clear()


class _HullMovingAverage:
    def __init__(self, period: int) -> None:
        half = max(1, floor(period / 2))
        root = max(1, floor(sqrt(period) + 0.5))
        self._half = _WeightedMovingAverage(half)
        self._full = _WeightedMovingAverage(period)
        self._root = _WeightedMovingAverage(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._root.reset()


class _RollingStdev:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            return None
        mean = sum(self._values) / self._period
        var = sum((v - mean) ** 2 for v in self._values) / self._period
        return var**0.5

    def reset(self) -> None:
        self._values.clear()


class HmaDualChannelPeakObvBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    restrictiveness: int = -40
    fast_channel_length: PositiveInt = 6
    fast_channel_margin: PositiveFloat = 3.2
    slow_channel_length: PositiveInt = 6
    slow_channel_margin: PositiveFloat = 1.5
    fast_hma_length: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 800
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HmaDualChannelPeakObvBracketFlip(Strategy):
    """Dual EMA/HMA channel peak entries with OBV correlation filter.

    FMZ index 5396 (趋势突破策略Extremely-Overfit-Trend-Breakout-Strategy.md).
    Executable Pine: ``TpeakLow/TpeakHigh`` entries with OBV correlation gate,
    dynamic-trend branch, ``peakHigh/peakLow`` closes, adaptive percent stops.
    Hard-coded Pine toggles preserved (``trendRestrict=false``,
    ``conservativeClose=false``). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-21: ``recentVol`` divides stdev by ``sqrt(lookback)``; trendiness
    uses ``(1 - Restrictiveness/100)``; adaptive stop scales stdev by
    ``(1 + stopLossFlexibility/5)``; entries gate on ``ROCallow`` only.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite entry closes the open
    position reduce-only first and defers the new side until ``on_position_closed``
    proves the account flat with no pending orders. The existing adaptive percent
    stop from the actual average entry price is kept as the loss exit (the base
    ``stop_loss_pct`` applies until the 360-bar deviation is available); a hit
    cancels orders and latches reduce-only closes until actually flat, with no entry
    on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop exit latch; the adaptive stop now reads the strategy position's average
    entry (``Portfolio.net_position`` returns a quantity, not a position).
    """

    def __init__(self, config: HmaDualChannelPeakObvBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_channel = ExponentialMovingAverage(int(config.fast_channel_length))
        self._slow_inner = ExponentialMovingAverage(int(config.slow_channel_length))
        self._slow_outer = ExponentialMovingAverage(int(config.slow_channel_length))
        self._fast_hma = _HullMovingAverage(int(config.fast_hma_length))
        self._recent_vol = _RollingStdev(_VOLATILITY_LOOKBACK)
        self._price_dev = _RollingStdev(360)
        self._volume_ma = ExponentialMovingAverage(14)
        self._volume_cutoff = ExponentialMovingAverage(5)
        self._prev_volume_ma: float | None = None
        self._roc_ema = ExponentialMovingAverage(30)
        self._closes: deque[float] = deque(maxlen=721)
        self._obv_prices: deque[float] = deque(maxlen=10)
        self._obv_values: deque[float] = deque(maxlen=10)
        self._obv = 0.0
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_fast_hma: float | None = None
        self._prev_fast_ub: float | None = None
        self._prev_fast_lb: float | None = None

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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_pct = float(state["stop_pct"]) if state is not None else float(self.config.stop_loss_pct)
        stop_hit = in_position and self._stop_hit(close, is_long=is_long, stop_pct=stop_pct)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return
        if (state["close_long"] and is_long) or (state["close_short"] and is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if state["long_entry"] and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif state["short_entry"] and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _stop_hit(self, price: float, *, is_long: bool, stop_pct: float) -> bool:
        """Close-based adaptive stop from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if is_long:
            return price * 100.0 <= entry * (100.0 - stop_pct)
        return price * 100.0 >= entry * (100.0 + stop_pct)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        price = bar.close.as_double()
        open_px = bar.open.as_double()
        volume = bar.volume.as_double()
        self._fast_channel.update_raw(price)
        self._slow_inner.update_raw(price)
        if not self._slow_inner.initialized:
            return None
        slow_inner_val = float(self._slow_inner.value)
        self._slow_outer.update_raw(slow_inner_val)
        if not self._slow_outer.initialized:
            return None
        fast_hma = self._fast_hma.update(price)
        recent_vol_raw = self._recent_vol.update(price)
        recent_vol = (
            recent_vol_raw / sqrt(_VOLATILITY_LOOKBACK)
            if recent_vol_raw is not None
            else None
        )
        price_dev_raw = self._price_dev.update(price)
        price_dev = (
            price_dev_raw * (1.0 + _STOP_LOSS_FLEXIBILITY / 5.0)
            if price_dev_raw is not None
            else None
        )
        self._volume_ma.update_raw(volume)
        if not self._fast_channel.initialized or fast_hma is None or recent_vol is None:
            self._update_obv(price, volume)
            self._closes.append(price)
            self._prev_close = price
            self._prev_open = open_px
            return None

        channel_restrict = 1.0 + (self.config.restrictiveness / 100.0)
        trendiness_restrict = 1.0 - (self.config.restrictiveness / 100.0)
        vol_imp = 3.2 * channel_restrict
        fast_mid = float(self._fast_channel.value)
        fast_ub = fast_mid * (1.0 + self.config.fast_channel_margin / 1000.0) + recent_vol * vol_imp
        fast_lb = fast_mid * (1.0 - self.config.fast_channel_margin / 1000.0) - recent_vol * vol_imp
        slow_mid = float(self._slow_outer.value)
        slow_ub = slow_mid * (1.0 + self.config.slow_channel_margin / 2000.0) + recent_vol * vol_imp
        slow_lb = slow_mid * (1.0 - self.config.slow_channel_margin / 2000.0) - recent_vol * vol_imp

        cbull = self._prev_close is not None and price > self._prev_close
        cbear = self._prev_close is not None and price < self._prev_close
        t_peak_high = fast_hma > fast_ub and fast_ub > slow_ub
        t_peak_low = fast_hma < fast_ub and fast_lb < slow_lb
        peak_high = fast_hma > fast_ub and fast_lb > slow_ub
        peak_low = fast_hma < fast_lb and fast_ub < slow_lb

        self._closes.append(price)
        trend_up = trend_down = False
        if len(self._closes) > 360:
            trend_val = (price - self._closes[-361]) / price
            trend_up = trend_val > 0.0
            trend_down = trend_val < 0.0

        trendiness = 0.0
        if len(self._closes) >= 360:
            window = list(self._closes)[-360:]
            mean = sum(window) / len(window)
            stdev = (sum((v - mean) ** 2 for v in window) / len(window)) ** 0.5
            trendiness = (stdev / price) * trendiness_restrict

        longterm_trend = 0.0
        if len(self._closes) > 720:
            longterm_trend = (price - self._closes[0]) / price

        dynamic_trend = abs(trendiness * 100.0) < (3.8 + longterm_trend * 1.5)

        roc_allow = True
        if len(self._closes) > 80:
            roc_val = (price - self._closes[-81]) / self._closes[-81] * 100.0
            self._roc_ema.update_raw(roc_val)
            if self._roc_ema.initialized:
                roc_allow = abs(float(self._roc_ema.value)) < 5.6

        volume_decrease = True
        if self._volume_ma.initialized and self._prev_volume_ma is not None:
            cutoff_base = self._prev_volume_ma * (1.0 - 3.8 / 100.0)
            self._volume_cutoff.update_raw(cutoff_base)
            if self._volume_cutoff.initialized:
                volume_decrease = float(self._volume_ma.value) < float(self._volume_cutoff.value)
        if self._volume_ma.initialized:
            self._prev_volume_ma = float(self._volume_ma.value)

        obv_allow = self._obv_correlation(price) >= 0.89

        long_entry = short_entry = False
        if dynamic_trend:
            if trend_up and cbear and t_peak_low and volume_decrease and roc_allow and obv_allow:
                long_entry = True
            if trend_down and cbull and t_peak_high and volume_decrease and roc_allow and obv_allow:
                short_entry = True
        else:
            if t_peak_low and obv_allow:
                long_entry = True
            if t_peak_high and obv_allow:
                short_entry = True

        stop_pct = float(self.config.stop_loss_pct)
        if price_dev is not None:
            stop_pct = self.config.stop_loss_pct * (1.0 + (price_dev / price))

        self._update_obv(price, volume)
        self._prev_close = price
        self._prev_open = open_px
        self._prev_fast_hma = fast_hma
        self._prev_fast_ub = fast_ub
        self._prev_fast_lb = fast_lb

        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "close_long": peak_high,
            "close_short": peak_low,
            "stop_pct": stop_pct,
        }

    def _update_obv(self, price: float, volume: float) -> None:
        if self._prev_close is not None:
            if price > self._prev_close:
                self._obv += volume
            elif price < self._prev_close:
                self._obv -= volume
        self._obv_prices.append(price)
        self._obv_values.append(self._obv)

    def _obv_correlation(self, price: float) -> float:
        if len(self._obv_prices) < 10:
            return 0.0
        xs = list(self._obv_prices)
        ys = list(self._obv_values)
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False))
        var_x = sum((x - mean_x) ** 2 for x in xs)
        var_y = sum((y - mean_y) ** 2 for y in ys)
        if var_x <= 0 or var_y <= 0:
            return 0.0
        return cov / ((var_x**0.5) * (var_y**0.5))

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_channel.reset()
        self._slow_inner.reset()
        self._slow_outer.reset()
        self._fast_hma.reset()
        self._recent_vol.reset()
        self._price_dev.reset()
        self._volume_ma.reset()
        self._volume_cutoff.reset()
        self._roc_ema.reset()
        self._closes.clear()
        self._obv_prices.clear()
        self._obv_values.clear()
        self._obv = 0.0
        self._prev_close = None
        self._prev_open = None
        self._prev_fast_hma = None
        self._prev_fast_ub = None
        self._prev_fast_lb = None
        self._prev_volume_ma = None
        self._exit_pending = False
        self._deferred_entry = None

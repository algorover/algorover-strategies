from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-pivot-adx-long"


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = highs[center] if highs[center] >= max(highs[:center] + highs[center + 1 :]) else None
        pl = lows[center] if lows[center] <= min(lows[:center] + lows[center + 1 :]) else None
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class _StppPivotSuperTrend:
    """Pine STPP pivot-center SuperTrend from FMZ 3620."""

    def __init__(self, factor: float) -> None:
        self._factor = factor
        self._center: float | None = None
        self._t_up: float | None = None
        self._t_down: float | None = None
        self._trend = 1
        self._prev_close: float | None = None

    def update(
        self,
        close: float,
        pivot_high: float | None,
        pivot_low: float | None,
        atr: float | None,
    ) -> tuple[float | None, bool, bool]:
        last_pp = pivot_high if pivot_high is not None else pivot_low
        if last_pp is not None:
            if self._center is None:
                self._center = last_pp
            else:
                self._center = (self._center * 2.0 + last_pp) / 3.0
        if atr is None or self._center is None or self._t_up is None or self._t_down is None:
            if atr is not None and self._center is not None:
                up = self._center - self._factor * atr
                dn = self._center + self._factor * atr
                self._t_up, self._t_down = up, dn
            self._prev_close = close
            return None, False, False

        up = self._center - self._factor * atr
        dn = self._center + self._factor * atr
        prev_close = close if self._prev_close is None else self._prev_close
        prior_t_up, prior_t_down = self._t_up, self._t_down
        self._t_up = max(up, prior_t_up) if prev_close > prior_t_up else up
        self._t_down = min(dn, prior_t_down) if prev_close < prior_t_down else dn
        if close > prior_t_down:
            self._trend = 1
        elif close < prior_t_up:
            self._trend = -1
        self._prev_close = close
        trailing = self._t_up if self._trend == 1 else self._t_down
        bullish = close > trailing
        bearish = close < trailing
        return trailing, bullish, bearish

    def reset(self) -> None:
        self._center = self._t_up = self._t_down = self._prev_close = None
        self._trend = 1


class _PineV4Adx:
    """Pine v4 Wilder ADX block from FMZ 3620 (SMA of DX)."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._dx_values: deque[float] = deque(maxlen=length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        true_range = max(
            high - low,
            abs(high - self._prev_close),
            abs(low - self._prev_close),
        )
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = max(up_move, 0.0) if up_move > down_move else 0.0
        minus_dm = max(down_move, 0.0) if down_move > up_move else 0.0
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        length = self._length
        if self._smoothed_tr == 0.0:
            self._smoothed_tr = true_range
            self._smoothed_plus = plus_dm
            self._smoothed_minus = minus_dm
            return
        self._smoothed_tr += true_range - self._smoothed_tr / length
        self._smoothed_plus += plus_dm - self._smoothed_plus / length
        self._smoothed_minus += minus_dm - self._smoothed_minus / length
        if self._smoothed_tr == 0.0:
            return
        di_plus = 100.0 * self._smoothed_plus / self._smoothed_tr
        di_minus = 100.0 * self._smoothed_minus / self._smoothed_tr
        denom = di_plus + di_minus
        dx = abs(di_plus - di_minus) / (denom if denom != 0.0 else 1.0) * 100.0
        self._dx_values.append(dx)
        if len(self._dx_values) < length:
            return
        self.adx = sum(self._dx_values) / length
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._smoothed_tr = self._smoothed_plus = self._smoothed_minus = 0.0
        self._dx_values.clear()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class SupertrendPivotAdxLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 2
    atr_factor: PositiveFloat = 5.0
    atr_period: PositiveInt = 20
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    ma_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendPivotAdxLong(Strategy):
    """Pivot-center SuperTrend long with ADX and SMA filters.

    FMZ index 3620 (ADX-Filtered-SuperTrend-Pivot-Trading-Strategy.md). Long when
    ``close > Trailingsl`` (pivot SuperTrend), ``SMA(21) < close``, and ``ADX > 25``;
    close long when ``close < Trailingsl``. Long-only — no short leg in Pine.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17 review: fold confirmed pivots into the SuperTrend
    center on every bar (Pine updates ``center`` even while ATR/MA/ADX are
    still ``na``); band/trade gating stays after those indicators initialize.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); one long position, no entry
    while a position or pending order exists. The source has no loss exit, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    completed bars; it cancels open orders and closes reduce-only, latched until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent loss exit from
    avg_px_open and exit latch.
    """

    def __init__(self, config: SupertrendPivotAdxLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.pivot_period)
        self._pivots = _PivotTracker(period, period)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._stpp = _StppPivotSuperTrend(float(config.atr_factor))
        self._adx = _PineV4Adx(int(config.adx_length))
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None:
            return
        bullish, bearish, buy, _ = signals
        close = bar.close.as_double()
        if is_long and bearish:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ph, pl = self._pivots.update(high, low)
        self._atr.update_raw(high, low, close)
        self._adx.update(high, low, close)
        self._ma.update_raw(close)
        atr = float(self._atr.value) if self._atr.initialized else None
        _, bullish, bearish = self._stpp.update(close, ph, pl, atr)
        if not trade:
            return None
        if not self._atr.initialized or not self._adx.initialized or not self._ma.initialized:
            return None
        ma = float(self._ma.value)
        buy = bullish and ma < close and self._adx.adx > float(self.config.adx_threshold)
        return bullish, bearish, buy, False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._atr.reset()
        self._stpp.reset()
        self._adx.reset()
        self._ma.reset()
        self._exit_pending = False

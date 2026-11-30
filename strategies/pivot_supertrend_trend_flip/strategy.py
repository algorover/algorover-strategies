from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-supertrend-trend-flip"


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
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


class _PivotPointSuperTrend:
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
        atr: float,
    ) -> tuple[bool, bool, int]:
        last_pp = pivot_high if pivot_high is not None else pivot_low
        if last_pp is not None:
            if self._center is None:
                self._center = last_pp
            else:
                self._center = (self._center * 2.0 + last_pp) / 3.0
        if self._center is None:
            return False, False, self._trend

        up = self._center - self._factor * atr
        dn = self._center + self._factor * atr
        prev_close = close if self._prev_close is None else self._prev_close
        if self._t_up is None or self._t_down is None:
            self._t_up, self._t_down = up, dn
            self._prev_close = close
            return False, False, self._trend

        prior_t_up, prior_t_down, prior_trend = self._t_up, self._t_down, self._trend
        self._t_up = max(up, prior_t_up) if prev_close > prior_t_up else up
        self._t_down = min(dn, prior_t_down) if prev_close < prior_t_down else dn
        if close > prior_t_down:
            self._trend = 1
        elif close < prior_t_up:
            self._trend = -1
        self._prev_close = close
        buy = self._trend == 1 and prior_trend == -1
        sell = self._trend == -1 and prior_trend == 1
        return buy, sell, self._trend

    def reset(self) -> None:
        self._center = self._t_up = self._t_down = self._prev_close = None
        self._trend = 1


class PivotSupertrendTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 2
    atr_factor: PositiveFloat = 3.0
    atr_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class PivotSupertrendTrendFlip(Strategy):
    """Pivot-point SuperTrend flip with trend-change flatten.

    FMZ index 4072 (Pivot-SuperTrend-Strategy-Across-Multiple-Timeframes.md). Executable Pine
    enters long/short on SuperTrend direction flip (prd=2, ATR factor=3, ATR period=10) and
    calls ``strategy.close_all()`` when ``change(Trend)``; default ``usecenter`` is false so
    half-close on center line is omitted. ``close_all`` on trend change closes reduce-only;
    a same-bar entry opens only after the close fills (V3). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotSupertrendTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.pivot_period)
        self._pivots = _PivotTracker(period, period)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._stpp = _PivotPointSuperTrend(float(config.atr_factor))
        self._prev_trend: int | None = None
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
        buy, sell, trend = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if buy is None or self._has_pending():
            return
        close = bar.close.as_double()
        trend_changed = self._prev_trend is not None and trend != self._prev_trend
        if trend_changed and (is_long or is_short):
            # close_all on trend change; a same-bar entry opens only once flat.
            if buy:
                self._flip(OrderSide.BUY, close)
            elif sell:
                self._flip(OrderSide.SELL, close)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif sell:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
        self._prev_trend = trend

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None, int | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ph, pl = self._pivots.update(high, low)
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return None, None, None
        buy, sell, trend = self._stpp.update(close, ph, pl, float(self._atr.value))
        if not trade:
            self._prev_trend = trend
            return None, None, trend
        return buy, sell, trend

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._pivots.reset()
        self._atr.reset()
        self._stpp.reset()
        self._prev_trend = None
        self._exit_pending = False
        self._deferred_entry = None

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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-pp-supertrend-ma-filter-flip"


class _PivotTracker:
    def __init__(self, period: int) -> None:
        self._period = period
        self._window = 2 * period + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._period
        ph = highs[center]
        pl = lows[center]
        high_confirmed = ph >= max(highs[:center]) and ph > max(highs[center + 1 :])
        low_confirmed = pl <= min(lows[:center]) and pl < min(lows[center + 1 :])
        if high_confirmed:
            return ph
        if low_confirmed:
            return pl
        return None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class _PivotPointSuperTrend:
    """PP SuperTrend from FMZ 5329 (prd=2, factor=3, atr period=10)."""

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
        pivot: float | None,
        atr: float,
    ) -> tuple[bool, bool]:
        if pivot is not None:
            self._center = pivot if self._center is None else (self._center * 2.0 + pivot) / 3.0
        if self._center is None:
            return False, False

        up = self._center - self._factor * atr
        dn = self._center + self._factor * atr
        prev_close = self._prev_close
        if self._t_up is None or self._t_down is None:
            self._t_up, self._t_down = up, dn
            self._prev_close = close
            return False, False

        prior_t_up, prior_t_down, prior_trend = self._t_up, self._t_down, self._trend
        prev_bar_close = close if prev_close is None else prev_close
        self._t_up = max(up, prior_t_up) if prev_bar_close > prior_t_up else up
        self._t_down = min(dn, prior_t_down) if prev_bar_close < prior_t_down else dn
        if close > prior_t_down:
            self._trend = 1
        elif close < prior_t_up:
            self._trend = -1
        self._prev_close = close
        buy = self._trend == 1 and prior_trend == -1
        sell = self._trend == -1 and prior_trend == 1
        return buy, sell

    def reset(self) -> None:
        self._center = self._t_up = self._t_down = self._prev_close = None
        self._trend = 1


class _ClassicHl2SuperTrend:
    """Classic hl2 SuperTrend with separate trend state (FMZ 5329 filter block)."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        hl2 = (high + low) / 2.0
        raw_up = hl2 - self.multiplier * atr
        raw_down = hl2 + self.multiplier * atr
        if self.up is None or self.down is None:
            up1, dn1, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            up1, dn1, prior_trend = self.up, self.down, self.trend
            prev_close = self.prev_close if self.prev_close is not None else close
            self.up = max(raw_up, up1) if prev_close > up1 else raw_up
            self.down = min(raw_down, dn1) if prev_close < dn1 else raw_down
        if prior_trend == -1 and close > dn1:
            self.trend = 1
        elif prior_trend == 1 and close < up1:
            self.trend = -1
        self.prev_close = close
        long_flip = self.trend == 1 and prior_trend == -1
        short_flip = self.trend == -1 and prior_trend == 1
        return long_flip, short_flip

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class PivotPpSupertrendMaFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 2
    pp_atr_factor: PositiveFloat = 3.0
    pp_atr_period: PositiveInt = 10
    st_atr_period: PositiveInt = 10
    st_atr_multiplier: PositiveFloat = 3.0
    ma_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class PivotPpSupertrendMaFilterFlip(Strategy):
    """Pivot-point SuperTrend plus classic SuperTrend/MA filter flip.

    FMZ index 5329 (Pivot-Point-SuperTrend-Strategy.md). Long on
    ``(classic trend flip up and close > SMA(20)) or PP buy flip``; short on
    ``(classic trend flip down and close < SMA(20)) or PP sell flip``. Pine
    ``window()`` date filter omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first;
    the entry opens only in ``on_position_closed`` once flat with nothing pending. The
    source exits are opposite flips only, so ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: PivotPpSupertrendMaFilterFlipConfig) -> None:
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
        self._pivots = _PivotTracker(period)
        self._pp_atr = AverageTrueRange(int(config.pp_atr_period), ma_type=MovingAverageType.WILDER)
        self._st_atr = AverageTrueRange(int(config.st_atr_period), ma_type=MovingAverageType.WILDER)
        self._pp_st = _PivotPointSuperTrend(float(config.pp_atr_factor))
        self._classic_st = _ClassicHl2SuperTrend(float(config.st_atr_multiplier))
        self._ma = SimpleMovingAverage(int(config.ma_period))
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
        signals = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        side = None
        if long_sig:
            if not is_long:
                side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close first; the entry opens only once the account is flat.
            self._flip(side, close)
        else:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        pivot = self._pivots.update(high, low)
        self._pp_atr.update_raw(high, low, close)
        self._st_atr.update_raw(high, low, close)
        self._ma.update_raw(close)
        if not (self._pp_atr.initialized and self._st_atr.initialized and self._ma.initialized):
            return None
        pp_buy, pp_sell = self._pp_st.update(close, pivot, float(self._pp_atr.value))
        classic_long, classic_short = self._classic_st.update(
            high,
            low,
            close,
            float(self._st_atr.value),
        )
        ma_val = float(self._ma.value)
        if not trade:
            return None
        long_sig = (classic_long and close > ma_val) or pp_buy
        short_sig = (classic_short and close < ma_val) or pp_sell
        return long_sig, short_sig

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
        """Close the open position first; open only once actually flat."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._pp_atr.reset()
        self._st_atr.reset()
        self._pp_st.reset()
        self._classic_st.reset()
        self._ma.reset()
        self._exit_pending = False
        self._deferred_entry = None

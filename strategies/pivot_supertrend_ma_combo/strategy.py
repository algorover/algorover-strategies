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


STRATEGY_SLUG = "pivot-supertrend-ma-combo"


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
    ) -> tuple[bool, bool]:
        last_pp = pivot_high if pivot_high is not None else pivot_low
        if last_pp is not None:
            if self._center is None:
                self._center = last_pp
            else:
                self._center = (self._center * 2.0 + last_pp) / 3.0
        if self._center is None:
            return False, False

        up = self._center - self._factor * atr
        dn = self._center + self._factor * atr
        prev_close = close if self._prev_close is None else self._prev_close
        if self._t_up is None or self._t_down is None:
            self._t_up, self._t_down = up, dn
            self._prev_close = close
            return False, False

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
        return buy, sell

    def reset(self) -> None:
        self._center = self._t_up = self._t_down = self._prev_close = None
        self._trend = 1


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self._multiplier = multiplier
        self._up: float | None = None
        self._down: float | None = None
        self._trend = 1
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        src = (high + low + close) / 3.0
        up = src - self._multiplier * atr
        dn = src + self._multiplier * atr
        if self._up is None or self._down is None:
            prior_up, prior_down, prior_trend = up, dn, self._trend
            self._up, self._down = up, dn
        else:
            prior_up, prior_down, prior_trend = self._up, self._down, self._trend
            prev_close = close if self._prev_close is None else self._prev_close
            self._up = max(up, prior_up) if prev_close > prior_up else up
            self._down = min(dn, prior_down) if prev_close < prior_down else dn
        if prior_trend == -1 and close > prior_down:
            self._trend = 1
        elif prior_trend == 1 and close < prior_up:
            self._trend = -1
        self._prev_close = close
        return self._trend == 1 and prior_trend == -1, self._trend == -1 and prior_trend == 1

    def reset(self) -> None:
        self._up = self._down = self._prev_close = None
        self._trend = 1


class PivotSupertrendMaComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 1
    pp_atr_factor: PositiveFloat = 4.0
    pp_atr_period: PositiveInt = 72
    st_atr_period: PositiveInt = 3
    st_atr_multiplier: PositiveFloat = 4.0
    ma_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotSupertrendMaCombo(Strategy):
    """Pivot-point SuperTrend plus filtered classic SuperTrend entries.

    FMZ index 3429 (Trend-Following-Strategy-Based-on-Support-Resistance-and-Momentum-Indicators-Across-Multiple-Timeframes.md).
    Executable Pine: long on (classic SuperTrend flip up with close above SMA(20)) OR pivot
    SuperTrend buy flip; short closes long then opens on filtered bearish flip OR pivot sell
    flip. Plot-only EMA stack and date-window inputs omitted. Source chart ``period: 1d``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotSupertrendMaComboConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotTracker(int(config.pivot_period), int(config.pivot_period))
        self._pp_atr = AverageTrueRange(config.pp_atr_period, ma_type=MovingAverageType.WILDER)
        self._st_atr = AverageTrueRange(config.st_atr_period, ma_type=MovingAverageType.WILDER)
        self._ma = SimpleMovingAverage(config.ma_period)
        self._pp_st = _PivotPointSuperTrend(config.pp_atr_factor)
        self._classic_st = _ClassicSuperTrend(config.st_atr_multiplier)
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
        long_sig, short_sig = self._advance(bar, trade=True)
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
        if long_sig is None or self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool | None, bool | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ph, pl = self._pivots.update(high, low)
        self._pp_atr.update_raw(high, low, close)
        self._st_atr.update_raw(high, low, close)
        self._ma.update_raw(close)
        if not self._pp_atr.initialized or not self._st_atr.initialized or not self._ma.initialized:
            return None, None
        bsignal, ssignal = self._pp_st.update(close, ph, pl, self._pp_atr.value)
        buy_flip, sell_flip = self._classic_st.update(high, low, close, self._st_atr.value)
        if not trade:
            return None, None
        ma = self._ma.value
        long_sig = (buy_flip and close > ma) or bsignal
        short_sig = (sell_flip and close < ma) or ssignal
        return long_sig, short_sig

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
        self._pp_atr.reset()
        self._st_atr.reset()
        self._ma.reset()
        self._pp_st.reset()
        self._classic_st.reset()
        self._exit_pending = False
        self._deferred_entry = None

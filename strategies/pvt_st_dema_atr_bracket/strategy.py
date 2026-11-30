from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan, pi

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pvt-st-dema-atr-bracket"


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
        self.trend = 1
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
        prior_t_up, prior_t_down, prior_trend = self._t_up, self._t_down, self.trend
        self._t_up = max(up, prior_t_up) if prev_close > prior_t_up else up
        self._t_down = min(dn, prior_t_down) if prev_close < prior_t_down else dn
        if close > prior_t_down:
            self.trend = 1
        elif close < prior_t_up:
            self.trend = -1
        self._prev_close = close
        buy = self.trend == 1 and prior_trend == -1
        sell = self.trend == -1 and prior_trend == 1
        return buy, sell

    def reset(self) -> None:
        self._center = self._t_up = self._t_down = self._prev_close = None
        self.trend = 1


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self._multiplier = multiplier
        self.up = 0.0
        self.dn = 0.0
        self.trend = 1
        self._prev_close: float | None = None
        self._initialized = False

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        src = (high + low) / 2.0
        up = src - self._multiplier * atr
        dn = src + self._multiplier * atr
        if not self._initialized:
            self.up, self.dn = up, dn
            self._prev_close = close
            self._initialized = True
            return False, False
        up1, dn1, prior_trend = self.up, self.dn, self.trend
        prev_close = close if self._prev_close is None else self._prev_close
        if prev_close > up1:
            up = max(up, up1)
        if prev_close < dn1:
            dn = min(dn, dn1)
        if prior_trend == -1 and close > dn1:
            self.trend = 1
        elif prior_trend == 1 and close < up1:
            self.trend = -1
        self.up, self.dn, self._prev_close = up, dn, close
        buy = self.trend == 1 and prior_trend == -1
        sell = self.trend == -1 and prior_trend == 1
        return buy, sell

    def reset(self) -> None:
        self.up = self.dn = 0.0
        self._prev_close = None
        self.trend = 1
        self._initialized = False


class PvtStDemaAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 2
    pivot_atr_factor: PositiveFloat = 3.0
    pivot_atr_period: PositiveInt = 9
    dema_length: PositiveInt = 200
    use_dema_filter: bool = True
    use_dema_angle_filter: bool = True
    dema_angle_threshold: float = 0.0
    dema_angle_lookback: PositiveInt = 1
    use_ema_filter: bool = False
    ema1_length: PositiveInt = 21
    ema2_length: PositiveInt = 50
    ema3_length: PositiveInt = 200
    take_every_st_signal: bool = False
    stop_at_supertrend: bool = True
    move_sl_to_entry: bool = True
    sl_atr_mult: PositiveFloat = 2.5
    tp_atr_mult: PositiveFloat = 4.0
    st_atr_period: PositiveInt = 21
    st_atr_mult: PositiveFloat = 2.0
    bracket_atr_period: PositiveInt = 14
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PvtStDemaAtrBracket(Strategy):
    """Pivot SuperTrend flip entries with DEMA filters and ATR/ST brackets.

    FMZ index 4472 (布林带和RSI指标组合策略Bollinger-Bands-and-RSI-indicators-
    strategy.md). Executable Pine is ``Villa Dinamic Pivot Supertrend Strategy`` —
    no Bollinger or RSI in the code block; title is ignored. Long/short only when
    flat (``position_size == 0``). Default entry is pivot-ST flip plus DEMA distance
    and DEMA-angle filters (EMA stack and extra classic-ST signal default off).
    Brackets freeze at entry: SuperTrend ``up``/``dn`` when that trend agrees,
    else ``close ± sl_atr_mult * ATR(14)``; TP uses ``tp_atr_mult / sl_atr_mult``
    against that risk. ``move_sl`` lifts stop to entry when classic ST ``up``/``dn``
    crosses the entry. Pine 1% equity/stop sizing → managed ``order_fraction``. TV
    ``dr_test=Backtest`` 2021 window omitted (90-day research window is always
    in-range). Two-step TP default is off and omitted. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries only open when flat
    with no pending orders. The entry bracket is checked on every completed bar; a hit
    cancels open orders and closes reduce-only, latching until flat with nothing
    pending. A position without a strategy record or without a recorded bracket (for
    example after a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``
    replaces ``notional_fraction``), exit latch and restart protection.
    """

    def __init__(self, config: PvtStDemaAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.sl_atr_mult < 0.01 or config.tp_atr_mult < 0.01:
            raise ValueError("sl_atr_mult and tp_atr_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.pivot_period)
        self._pivots = _PivotTracker(period, period)
        self._pivot_atr = AverageTrueRange(int(config.pivot_atr_period), ma_type=MovingAverageType.WILDER)
        self._st_atr = AverageTrueRange(int(config.st_atr_period), ma_type=MovingAverageType.WILDER)
        self._bracket_atr = AverageTrueRange(int(config.bracket_atr_period), ma_type=MovingAverageType.WILDER)
        self._pvt_st = _PivotPointSuperTrend(float(config.pivot_atr_factor))
        self._classic_st = _ClassicSuperTrend(float(config.st_atr_mult))
        self._ema_fast = ExponentialMovingAverage(int(config.dema_length))
        self._ema_slow = ExponentialMovingAverage(int(config.dema_length))
        self._ema1 = ExponentialMovingAverage(int(config.ema1_length))
        self._ema2 = ExponentialMovingAverage(int(config.ema2_length))
        self._ema3 = ExponentialMovingAverage(int(config.ema3_length))
        lookback = int(config.dema_angle_lookback)
        self._dema_hist: deque[float] = deque(maxlen=lookback + 1)
        self._prior_st_up = 0.0
        self._prior_st_dn = 0.0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        state = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            self._maybe_move_stop(is_long=is_long)
        risk_exit = in_position and self._risk_exit(long=is_long, high=high, low=low)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            self._clear_trade()
            in_position = False
        if state is None or self._has_pending() or in_position:
            return

        close = bar.close.as_double()
        if state["long"]:
            self._enter(OrderSide.BUY, close, long=True, state=state)
        elif state["short"]:
            self._enter(OrderSide.SELL, close, long=False, state=state)

        # Same-bar bracket check once the entry is reflected in the portfolio.
        now_long = self.portfolio.is_net_long(self.config.instrument_id)
        now_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (now_long or now_short) and self._bracket_hit(long=now_long, high=high, low=low):
            self._latch_exit(True)

    def _risk_exit(self, *, long: bool, high: float, low: float) -> bool:
        """Bracket hit, or a position without a strategy record or recorded bracket."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded entry bracket (e.g. after a restart): exit rather than hold unprotected.
            return True
        return self._bracket_hit(long=long, high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ph, pl = self._pivots.update(high, low)
        self._pivot_atr.update_raw(high, low, close)
        self._st_atr.update_raw(high, low, close)
        self._bracket_atr.update_raw(high, low, close)
        self._ema_fast.update_raw(close)
        if self._ema_fast.initialized:
            self._ema_slow.update_raw(float(self._ema_fast.value))
        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        self._ema3.update_raw(close)
        pvt_buy = pvt_sell = st_buy = st_sell = False
        prior_up = self._classic_st.up
        prior_dn = self._classic_st.dn
        if self._pivot_atr.initialized:
            pvt_buy, pvt_sell = self._pvt_st.update(close, ph, pl, float(self._pivot_atr.value))
        if self._st_atr.initialized:
            st_buy, st_sell = self._classic_st.update(high, low, close, float(self._st_atr.value))
        self._prior_st_up = prior_up
        self._prior_st_dn = prior_dn
        if not (
            self._pivot_atr.initialized
            and self._st_atr.initialized
            and self._bracket_atr.initialized
            and self._ema_fast.initialized
            and self._ema_slow.initialized
        ):
            return None
        dema = 2.0 * float(self._ema_fast.value) - float(self._ema_slow.value)
        self._dema_hist.append(dema)
        lookback = int(self.config.dema_angle_lookback)
        if len(self._dema_hist) <= lookback:
            return None
        past = self._dema_hist[0]
        angle = atan((dema - past) / 0.0001) * (180.0 / pi)
        if not trade:
            return None

        ema_ok_long = True
        ema_ok_short = True
        if self.config.use_ema_filter:
            if not (self._ema1.initialized and self._ema2.initialized and self._ema3.initialized):
                return None
            ema_ok_long = float(self._ema1.value) > float(self._ema2.value) and float(
                self._ema2.value
            ) > float(self._ema3.value)
            ema_ok_short = float(self._ema1.value) < float(self._ema2.value) and float(
                self._ema2.value
            ) < float(self._ema3.value)
        dema_ok_long = (not self.config.use_dema_filter) or close > dema
        dema_ok_short = (not self.config.use_dema_filter) or close < dema
        thresh = float(self.config.dema_angle_threshold)
        angle_ok_long = (not self.config.use_dema_angle_filter) or angle >= thresh
        angle_ok_short = (not self.config.use_dema_angle_filter) or angle <= -thresh
        st_extra_long = self.config.take_every_st_signal and st_buy and self._pvt_st.trend == 1
        st_extra_short = self.config.take_every_st_signal and st_sell and self._pvt_st.trend == -1
        long_sig = ema_ok_long and dema_ok_long and angle_ok_long and (pvt_buy or st_extra_long)
        short_sig = ema_ok_short and dema_ok_short and angle_ok_short and (pvt_sell or st_extra_short)
        atr = float(self._bracket_atr.value)
        return {
            "long": long_sig,
            "short": short_sig,
            "atr": atr,
            "st_up": self._classic_st.up,
            "st_dn": self._classic_st.dn,
            "st_trend": self._classic_st.trend,
        }

    def _maybe_move_stop(self, *, is_long: bool) -> None:
        if not self.config.move_sl_to_entry or self._entry_price <= 0.0:
            return
        if is_long and self._classic_st.trend == 1:
            if self._prior_st_up < self._entry_price <= self._classic_st.up:
                self._stop_price = self._entry_price
        if (not is_long) and self._classic_st.trend == -1:
            if self._prior_st_dn > self._entry_price >= self._classic_st.dn:
                self._stop_price = self._entry_price

    def _bracket_levels(self, close: float, *, long: bool, state: dict) -> tuple[float, float]:
        atr = float(state["atr"])
        sl_mult = float(self.config.sl_atr_mult)
        tp_mult = float(self.config.tp_atr_mult)
        if long:
            if self.config.stop_at_supertrend and state["st_trend"] == 1:
                stop = float(state["st_up"])
                risk = close - stop
                take = close + risk * (tp_mult / sl_mult)
            else:
                stop = close - atr * sl_mult
                take = close + atr * tp_mult
        else:
            if self.config.stop_at_supertrend and state["st_trend"] == -1:
                stop = float(state["st_dn"])
                risk = stop - close
                take = close - risk * (tp_mult / sl_mult)
            else:
                stop = close + atr * sl_mult
                take = close - atr * tp_mult
        return stop, take

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, *, long: bool, state: dict) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        stop, take = self._bracket_levels(price, long=long, state=state)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        self._stop_price = stop
        self._take_profit_price = take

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
        self._pivot_atr.reset()
        self._st_atr.reset()
        self._bracket_atr.reset()
        self._pvt_st.reset()
        self._classic_st.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._ema1.reset()
        self._ema2.reset()
        self._ema3.reset()
        self._dema_hist.clear()
        self._prior_st_up = 0.0
        self._prior_st_dn = 0.0
        self._clear_trade()
        self._exit_pending = False

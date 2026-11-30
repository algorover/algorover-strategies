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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "weighted-multi-indicator-smart"

def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class WeightedMultiIndicatorSmartConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weight_trigger: PositiveInt = 2
    weight_str1: PositiveInt = 1
    weight_str2: PositiveInt = 1
    weight_str3: PositiveInt = 1
    weight_str4: PositiveInt = 1
    weight_str5: PositiveInt = 1
    delay_macd: PositiveInt = 2
    delay_srsi: PositiveInt = 4
    delay_rsi: PositiveInt = 4
    delay_super: PositiveInt = 2
    delay_cross: PositiveInt = 2
    delay_exit: PositiveInt = 14
    ma1_period_macd: PositiveInt = 32
    ma2_period_macd: PositiveInt = 72
    long_rsi_stoch: PositiveFloat = 70.0
    short_rsi_stoch: PositiveFloat = 27.0
    rsi_length: PositiveInt = 28
    stoch_length: PositiveInt = 28
    smooth_k: PositiveInt = 6
    long_rsi2: PositiveFloat = 77.0
    short_rsi2: PositiveFloat = 30.0
    supertrend_period: PositiveInt = 4
    supertrend_mult: PositiveFloat = 2.4
    ma1_period_cross: PositiveInt = 92
    ma2_period_cross: PositiveInt = 164
    stop_loss_pct: PositiveFloat = 6.0
    take_profit_pct: PositiveFloat = 6.8
    allow_longs: bool = True
    allow_shorts: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WeightedMultiIndicatorSmart(Strategy):
    """Weighted MACD/StochRSI/RSI/Supertrend/MA cross consensus entries.

    FMZ index 3911 (Smart trading). Executable Pine ``str_0`` sums weighted sub-signals
    (MACD cross, Stoch RSI, RSI, Supertrend flip, MA cross) and enters when total
    weight >= ``weight_trigger``. Brackets use default 6% stop and 6.8% take-profit
    (first TP tier); multi-TP ladder and Telegram alerts omitted. Source ``period: 2d``
    unsupported on Binance → ``1-DAY-LAST-EXTERNAL``; bar lengths/delays ×2 for TF remap.
    2026-08-18 review: supertrend flip lag matches Pine ``trend[delay_super]``; delay_exit
    only gates stoch-RSI/RSI legs, not MACD/super/MA.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. Bracket exits cancel open orders and close reduce-only, latched
    until flat with nothing pending. After a restart an open position without bracket
    state gets its brackets rebuilt from the actual average fill (``avg_px_open``).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: WeightedMultiIndicatorSmartConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        cap = max(int(config.ma2_period_cross), int(config.ma2_period_macd), int(config.rsi_length)) + 16
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma1_macd = ExponentialMovingAverage(int(config.ma1_period_macd))
        self._ma2_macd = ExponentialMovingAverage(int(config.ma2_period_macd))
        self._macd_sig_hist: deque[float] = deque(maxlen=12)
        self._macd_long_hist: deque[bool] = deque(maxlen=8)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=cap)
        self._stoch_hist: deque[float] = deque(maxlen=cap)
        self._k_hist: deque[float] = deque(maxlen=8)
        self._ma1_cross = ExponentialMovingAverage(int(config.ma1_period_cross))
        self._ma2_cross = ExponentialMovingAverage(int(config.ma2_period_cross))
        self._cross_long_hist: deque[bool] = deque(maxlen=8)
        self._atr = AverageTrueRange(int(config.supertrend_period), ma_type=MovingAverageType.SIMPLE)
        self._supertrend_dir: int = 1
        self._supertrend_hist: deque[int] = deque(maxlen=8)
        self._st_up: float | None = None
        self._st_dn: float | None = None
        self._prev_close: float | None = None
        self._bars_since_entry = int(config.delay_exit)
        self._bars_since_close = int(config.delay_exit)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short

        bracket_hit = (
            in_position
            and not self._exit_pending
            and self._bracket_hit(long=is_long, high=high, low=low)
        )
        if bracket_hit:
            self._bars_since_close = 0

        signals = self._advance(bar, trade=True)
        if signals is not None:
            if in_position and not bracket_hit:
                self._bars_since_entry += 1
            else:
                self._bars_since_close += 1

        if self._exit_pending or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        trigger = int(self.config.weight_trigger)
        if self.config.allow_longs and signals["w_long"] >= trigger and not is_long:
            entry = (OrderSide.BUY, close)
        elif self.config.allow_shorts and signals["w_short"] >= trigger and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        self._bars_since_entry = 0
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(iid, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(entry=close, long=side == OrderSide.BUY)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0

        self._ma1_macd.update_raw(hl2)
        self._ma2_macd.update_raw(high)
        if not self._ma1_macd.initialized or not self._ma2_macd.initialized:
            return None
        macd = float(self._ma1_macd.value) - float(self._ma2_macd.value)
        self._macd_sig_hist.append(macd)
        if len(self._macd_sig_hist) < 9:
            return None
        signal = sum(list(self._macd_sig_hist)[-9:]) / 9.0
        macd_long = macd > signal
        self._macd_long_hist.append(macd_long)

        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rsi = float(self._rsi.value)
        self._rsi_hist.append(rsi)
        stoch_len = int(self.config.stoch_length)
        if len(self._rsi_hist) < stoch_len:
            return None
        rsi_window = list(self._rsi_hist)[-stoch_len:]
        rsi_min = min(rsi_window)
        rsi_max = max(rsi_window)
        stoch = 0.0 if rsi_max == rsi_min else 100.0 * (rsi - rsi_min) / (rsi_max - rsi_min)
        self._stoch_hist.append(stoch)
        smooth = int(self.config.smooth_k)
        if len(self._stoch_hist) < smooth:
            return None
        k = sum(list(self._stoch_hist)[-smooth:]) / smooth
        self._k_hist.append(k)

        self._ma1_cross.update_raw(close)
        self._ma2_cross.update_raw(close)
        if not self._ma1_cross.initialized or not self._ma2_cross.initialized:
            return None
        cross_long = float(self._ma1_cross.value) > float(self._ma2_cross.value)
        self._cross_long_hist.append(cross_long)

        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return None
        atr = float(self._atr.value)
        up = hl2 - float(self.config.supertrend_mult) * atr
        dn = hl2 + float(self.config.supertrend_mult) * atr
        if self._st_up is not None and self._prev_close is not None:
            up1 = self._st_up
            dn1 = self._st_dn if self._st_dn is not None else dn
            if self._prev_close > up1:
                up = max(up, up1)
            if self._prev_close < dn1:
                dn = min(dn, dn1)
            prev_dir = self._supertrend_dir
            if prev_dir == -1 and close > dn1:
                self._supertrend_dir = 1
            elif prev_dir == 1 and close < up1:
                self._supertrend_dir = -1
        self._st_up = up
        self._st_dn = dn
        self._prev_close = close
        self._supertrend_hist.append(self._supertrend_dir)

        if not trade:
            return {"w_long": 0.0, "w_short": 0.0}

        delay_exit = int(self.config.delay_exit)
        exit_ready = (
            self._bars_since_entry >= delay_exit and self._bars_since_close >= delay_exit
        )

        d_macd = int(self.config.delay_macd)
        d_srsi = int(self.config.delay_srsi)
        d_rsi = int(self.config.delay_rsi)
        d_super = int(self.config.delay_super)
        d_cross = int(self.config.delay_cross)

        long1 = self._cross_event(self._macd_long_hist, d_macd)
        short1 = self._cross_event_neg(self._macd_long_hist, d_macd)

        is_ob = k >= float(self.config.long_rsi_stoch)
        is_os = k <= float(self.config.short_rsi_stoch)
        long2 = (
            exit_ready
            and len(self._k_hist) > d_srsi
            and self._k_hist[-1 - d_srsi] <= float(self.config.short_rsi_stoch)
            and not is_ob
        )
        short2 = (
            exit_ready
            and len(self._k_hist) > d_srsi
            and self._k_hist[-1 - d_srsi] >= float(self.config.long_rsi_stoch)
            and not is_os
        )

        is_ob2 = rsi >= float(self.config.long_rsi2)
        is_os2 = rsi <= float(self.config.short_rsi2)
        long3 = (
            exit_ready
            and len(self._rsi_hist) > d_rsi
            and self._rsi_hist[-1 - d_rsi] <= float(self.config.short_rsi2)
            and not is_ob2
        )
        short3 = (
            exit_ready
            and len(self._rsi_hist) > d_rsi
            and self._rsi_hist[-1 - d_rsi] >= float(self.config.long_rsi2)
            and not is_os2
        )

        super_mid = max(d_super - 1, 0)
        long4 = (
            len(self._supertrend_hist) > d_super
            and self._supertrend_hist[-1] == 1
            and self._supertrend_hist[-1 - super_mid] == 1
            and self._supertrend_hist[-1 - d_super] == -1
        )
        short4 = (
            len(self._supertrend_hist) > d_super
            and self._supertrend_hist[-1] == -1
            and self._supertrend_hist[-1 - super_mid] == -1
            and self._supertrend_hist[-1 - d_super] == 1
        )

        long5 = self._cross_event(self._cross_long_hist, d_cross)
        short5 = self._cross_event_neg(self._cross_long_hist, d_cross)

        w = [
            int(self.config.weight_str1),
            int(self.config.weight_str2),
            int(self.config.weight_str3),
            int(self.config.weight_str4),
            int(self.config.weight_str5),
        ]
        signals_long = [long1, long2, long3, long4, long5]
        signals_short = [short1, short2, short3, short4, short5]
        w_long = sum(w[i] for i, sig in enumerate(signals_long) if sig)
        w_short = sum(w[i] for i, sig in enumerate(signals_short) if sig)
        return {"w_long": float(w_long), "w_short": float(w_short)}

    def _cross_event(self, hist: deque[bool], delay: int) -> bool:
        if len(hist) < delay + 1:
            return False
        cur = hist[-1]
        anchor = hist[-1 - max(delay - 1, 0)]
        lag = hist[-1 - delay]
        return cur and anchor and not lag

    def _cross_event_neg(self, hist: deque[bool], delay: int) -> bool:
        if len(hist) < delay + 1:
            return False
        cur = not hist[-1]
        anchor = not hist[-1 - max(delay - 1, 0)]
        lag = not hist[-1 - delay]
        return cur and anchor and not lag

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        tp = entry * float(self.config.take_profit_pct) / 100.0
        sl = entry * float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry + tp
            self._stop_price = entry - sl
        else:
            self._take_profit_price = entry - tp
            self._stop_price = entry + sl

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): rebuild the
            # percent brackets from the actual average fill, or exit if none exists.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                return True
            self._set_brackets(entry=float(positions[0].avg_px_open), long=long)
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._ma1_macd.reset()
        self._ma2_macd.reset()
        self._macd_sig_hist.clear()
        self._macd_long_hist.clear()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._stoch_hist.clear()
        self._k_hist.clear()
        self._ma1_cross.reset()
        self._ma2_cross.reset()
        self._cross_long_hist.clear()
        self._atr.reset()
        self._supertrend_dir = 1
        self._supertrend_hist.clear()
        self._st_up = None
        self._st_dn = None
        self._prev_close = None
        self._bars_since_entry = int(self.config.delay_exit)
        self._bars_since_close = int(self.config.delay_exit)
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    if not highs or len(highs) != len(lows):
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def pine_round(value: float) -> int:
    return int(math.floor(value + 0.5))


def sma_at(values: list[float], period: int, offset: int = 0) -> float | None:
    end = len(values) - offset
    start = end - period
    if start < 0 or end <= 0:
        return None
    window = values[start:end]
    if len(window) < period:
        return None
    return sum(window) / period


def value_at(values: list[float], offset: int) -> float | None:
    index = len(values) - 1 - offset
    if index < 0:
        return None
    return values[index]


def _graded_num(current: float, prev: float, signal: float) -> int:
    if current > 0 and current < prev and current < signal:
        return 1
    if current > 0 and current < prev and current > signal:
        return 2
    if current > 0 and current > prev and current < signal:
        return 2
    if current > 0 and current > prev and current > signal:
        return 3
    if current < 0 and current > prev and current > signal:
        return -1
    if current < 0 and current < prev and current > signal:
        return -2
    if current < 0 and current > prev and current < signal:
        return -2
    if current < 0 and current < prev and current < signal:
        return -3
    return 0


def _sin_cos_deg(value: float) -> float:
    radians = value * 2.0 * math.pi / 360.0
    return math.sin(radians) + math.cos(radians)


class ConfluenceTracker:
    """Stateful Dale Legan Confluence stance from FMZ index 3830 Pine."""

    def __init__(self, *, harmonic: int, buy_band: float, sell_band: float) -> None:
        self.harmonic = harmonic
        self.buy_band = buy_band
        self.sell_band = sell_band
        self.pos = 0
        self.stl = pine_round((harmonic * 2) - 1 - 0.5)
        self.itl = pine_round((self.stl * 2) - 1 - 0.5)
        self.ltl = pine_round((self.itl * 2) - 1 - 0.5)
        self.hoff = pine_round(harmonic / 2 - 0.5)
        self.soff = pine_round(self.stl / 2 - 0.5)
        self.ioff = pine_round(self.itl / 2 - 0.5)
        self._closes: list[float] = []
        self._ohlc4: list[float] = []
        self._x_havg: list[float] = []
        self._x_savg: list[float] = []
        self._x_iavg: list[float] = []
        self._x_lavg: list[float] = []
        self._xvalue5: list[float] = []
        self._xvalue6: list[float] = []
        self._xvalue7: list[float] = []
        self._xvalue13: list[float] = []
        self._xsum: list[float] = []
        self._xerr_sum: list[float] = []
        self._xmom: list[float] = []
        self._xvalue70: list[float] = []

    def reset(self) -> None:
        self.pos = 0
        self._closes.clear()
        self._ohlc4.clear()
        self._x_havg.clear()
        self._x_savg.clear()
        self._x_iavg.clear()
        self._x_lavg.clear()
        self._xvalue5.clear()
        self._xvalue6.clear()
        self._xvalue7.clear()
        self._xvalue13.clear()
        self._xsum.clear()
        self._xerr_sum.clear()
        self._xmom.clear()
        self._xvalue70.clear()

    def update(self, close: float, ohlc4: float) -> int:
        self._closes.append(close)
        self._ohlc4.append(ohlc4)
        h = self.harmonic
        stl, itl, ltl = self.stl, self.itl, self.ltl
        hoff, soff, ioff = self.hoff, self.soff, self.ioff

        x_havg = sma_at(self._closes, h)
        x_savg = sma_at(self._closes, stl)
        x_iavg = sma_at(self._closes, itl)
        x_lavg = sma_at(self._closes, ltl)
        if None in (x_havg, x_savg, x_iavg, x_lavg):
            return self.pos

        x_havg_off = value_at(self._x_havg, hoff)
        x_savg_soff = value_at(self._x_savg, soff)
        x_iavg_ioff = value_at(self._x_iavg, ioff)
        if None in (x_havg_off, x_savg_soff, x_iavg_ioff):
            self._append_series(x_havg, x_savg, x_iavg, x_lavg)
            return self.pos

        xvalue2 = x_savg - x_havg_off
        xvalue3 = x_iavg - x_savg_soff
        xvalue12 = x_lavg - x_iavg_ioff
        xmomsig = xvalue2 + xvalue3 + xvalue12

        x_lavg_ohlc = sma_at(self._ohlc4, ltl - 1)
        x_h2 = sma_at(self._closes, h - 1)
        x_s2 = sma_at(self._closes, stl - 1)
        x_i2 = sma_at(self._closes, itl - 1)
        x_l2 = sma_at(self._closes, ltl - 1)
        if None in (x_lavg_ohlc, x_h2, x_s2, x_i2, x_l2):
            self._append_series(x_havg, x_savg, x_iavg, x_lavg)
            return self.pos

        prev_x_havg = value_at(self._x_havg, 0)
        prev_x_savg = value_at(self._x_savg, 0)
        prev_x_iavg = value_at(self._x_iavg, 0)
        prev_x_lavg = value_at(self._x_lavg, 0)
        deriv_h = (x_havg * 2.0) - (prev_x_havg if prev_x_havg is not None else x_havg)
        deriv_s = (x_savg * 2.0) - (prev_x_savg if prev_x_savg is not None else x_savg)
        deriv_i = (x_iavg * 2.0) - (prev_x_iavg if prev_x_iavg is not None else x_iavg)
        deriv_l = (x_lavg * 2.0) - (prev_x_lavg if prev_x_lavg is not None else x_lavg)

        sum_h = x_h2 * (h - 1)
        sum_s = x_s2 * (stl - 1)
        sum_i = x_i2 * (itl - 1)
        sum_l = x_lavg_ohlc * (ltl - 1)
        xvalue5 = (sum_h + h * deriv_h - sum_h) / h
        xvalue6 = (sum_s + stl * deriv_s - sum_s) / stl
        xvalue7 = (sum_i + itl * deriv_i - sum_i) / itl
        xvalue13 = (sum_l + ltl * deriv_l - sum_l) / ltl

        xvalue5_hoff = value_at(self._xvalue5, hoff)
        xvalue6_soff = value_at(self._xvalue6, soff)
        xvalue7_ioff = value_at(self._xvalue7, ioff)
        if None in (xvalue5_hoff, xvalue6_soff, xvalue7_ioff):
            self._append_derived(x_havg, x_savg, x_iavg, x_lavg, xvalue5, xvalue6, xvalue7, xvalue13)
            return self.pos

        value9 = xvalue6 - xvalue5_hoff
        value10 = xvalue7 - xvalue6_soff
        value14 = xvalue13 - xvalue7_ioff
        xmom = value9 + value10 + value14

        ht = _sin_cos_deg(xvalue5)
        hta = _sin_cos_deg(x_havg)
        st = _sin_cos_deg(xvalue6)
        sta = _sin_cos_deg(x_savg)
        it = _sin_cos_deg(xvalue7)
        ita = _sin_cos_deg(x_iavg)
        x_sum = ht + st + it
        x_err = hta + sta + ita

        xsum_soff = value_at(self._xsum, soff)
        x_havg_soff = value_at(self._x_havg, soff)
        if xsum_soff is None or x_havg_soff is None:
            self._append_derived(
                x_havg, x_savg, x_iavg, x_lavg, xvalue5, xvalue6, xvalue7, xvalue13, x_sum, xmom
            )
            return self.pos

        condition2 = (
            (x_sum > xsum_soff and x_havg < x_havg_soff)
            or (x_sum < xsum_soff and x_havg > x_havg_soff)
        )
        phase = -1.0 if condition2 else 1.0
        x_err_sum = (x_sum - x_err) * phase
        err_window = list(self._xerr_sum)[-soff:] if soff > 0 else []
        err_window.append(x_err_sum)
        x_err_sig = sum(err_window[-soff:]) / len(err_window[-soff:]) if err_window else x_err_sum

        xvalue70 = xvalue5 - xvalue13
        value70_window = list(self._xvalue70)[-h:] if h > 0 else []
        value70_window.append(xvalue70)
        xvalue71 = sum(value70_window[-h:]) / len(value70_window[-h:])

        prev_xerr = value_at(self._xerr_sum, 0)
        prev_xmom = value_at(self._xmom, 0)
        prev_xvalue70 = value_at(self._xvalue70, 0)
        err_num = _graded_num(
            x_err_sum,
            prev_xerr if prev_xerr is not None else x_err_sum,
            x_err_sig,
        )
        mom_num = _graded_num(
            xmom,
            prev_xmom if prev_xmom is not None else xmom,
            xmomsig,
        )
        tc_num = _graded_num(
            xvalue70,
            prev_xvalue70 if prev_xvalue70 is not None else xvalue70,
            xvalue71,
        )
        value42 = err_num + mom_num + tc_num
        if value42 > 0 and xvalue70 > 0:
            confluence = float(value42)
        elif value42 < 0 and xvalue70 < 0:
            confluence = float(value42)
        elif (value42 > 0 and xvalue70 < 0) or (value42 < 0 and xvalue70 > 0):
            confluence = value42 / 10.0
        else:
            confluence = 0.0

        res1 = confluence if confluence >= 1.0 else 0.0
        res2 = confluence if confluence <= -1.0 else 0.0
        res3 = 0.0 if confluence == 0.0 else (10.0 * confluence if -1.0 < confluence < 1.0 else 0.0)
        if res2 <= self.sell_band and res2 != 0.0:
            self.pos = -1
        elif res1 <= self.buy_band and res1 != 0.0:
            self.pos = 1
        elif res3 != 0.0:
            self.pos = 2
        self._append_derived(
            x_havg,
            x_savg,
            x_iavg,
            x_lavg,
            xvalue5,
            xvalue6,
            xvalue7,
            xvalue13,
            x_sum,
            xmom,
            x_err_sum,
            xvalue70,
        )
        return self.pos

    def _append_series(
        self,
        x_havg: float,
        x_savg: float,
        x_iavg: float,
        x_lavg: float,
    ) -> None:
        self._x_havg.append(x_havg)
        self._x_savg.append(x_savg)
        self._x_iavg.append(x_iavg)
        self._x_lavg.append(x_lavg)

    def _append_derived(
        self,
        x_havg: float,
        x_savg: float,
        x_iavg: float,
        x_lavg: float,
        xvalue5: float,
        xvalue6: float,
        xvalue7: float,
        xvalue13: float,
        x_sum: float | None = None,
        xmom: float | None = None,
        x_err_sum: float | None = None,
        xvalue70: float | None = None,
    ) -> None:
        self._append_series(x_havg, x_savg, x_iavg, x_lavg)
        self._xvalue5.append(xvalue5)
        self._xvalue6.append(xvalue6)
        self._xvalue7.append(xvalue7)
        self._xvalue13.append(xvalue13)
        if x_sum is not None:
            self._xsum.append(x_sum)
        if xmom is not None:
            self._xmom.append(xmom)
        if x_err_sum is not None:
            self._xerr_sum.append(x_err_sum)
        if xvalue70 is not None:
            self._xvalue70.append(xvalue70)


class Combo123ReversalConfluenceStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_stoch_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    harmonic: PositiveInt = 10
    buy_band: float = 9.0
    sell_band: float = -9.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90


class Combo123ReversalConfluenceStance(Strategy):
    """123 Reversal AND Dale Legan Confluence combo stance.

    FMZ index 3830 (多因子模型动量反转策略Moment-Reversal-Strategy-Based-on-Multi-factor-Model.md).
    Pine ANDs Reversal123 with Confluence sticky stance; ``strategy.close_all`` on neutral.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-17: Confluence uses stateful Pine series offsets, derivatives on SMA history, and Phase/ErrSig.
    """

    def __init__(self, config: Combo123ReversalConfluenceStanceConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.reversal_stoch_period), 100, 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._ohlc4: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_pos = 0
        self._confluence = ConfluenceTracker(
            harmonic=int(config.harmonic),
            buy_band=float(config.buy_band),
            sell_band=float(config.sell_band),
        )
        self._desired = 0
        self._pending_target: int | None = None
        self._sizing_rejected_target: int | None = None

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        ohlc4 = (open_px + high + low + close) / 4.0
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._ohlc4.append(ohlc4)

        self._confluence_pos = self._confluence.update(close, ohlc4)

        if len(self._closes) < 3:
            return

        stoch_period = int(self.config.reversal_stoch_period)
        if len(self._highs) >= stoch_period:
            highs_window = tuple(list(self._highs)[-stoch_period:])
            lows_window = tuple(list(self._lows)[-stoch_period:])
            raw = stochastic_value(close, highs_window, lows_window)
            if raw is not None:
                self._raw_stoch.append(raw)
            if self._raw_stoch:
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
            d_period = int(self.config.stochastic_d_period)
            if len(self._fast_stoch) >= d_period:
                slow = sum(self._fast_stoch) / len(self._fast_stoch)
                fast_val = self._fast_stoch[-1]
                closes3 = (self._closes[-3], self._closes[-2], self._closes[-1])
                self._reversal_pos = reversal123_state(
                    closes3,
                    fast=fast_val,
                    slow=slow,
                    level=float(self.config.stochastic_level),
                    previous=self._reversal_pos,
                )

        combined = 0
        if self._reversal_pos == 1 and self._confluence_pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._confluence_pos == -1:
            combined = -1

        if self.config.trade_reverse and combined != 0:
            combined = -combined

        if not trade:
            self._desired = combined
            return
        self._apply_target(combined, close)
        return

    def _apply_target(self, desired: int, close: float) -> None:
        # sizing 确定性拒绝需修正输入；异步委托结束后仍按真实持仓收敛。
        target = desired
        if target != self._sizing_rejected_target:
            self._sizing_rejected_target = None
        cancel_requested = self._cancel_stale_entries(target)
        if cancel_requested or self._has_pending():
            self._pending_target = target
            return
        if (target == self._sizing_rejected_target and target != 0
                and not self.portfolio.is_net_long(self.config.instrument_id)
                and not self.portfolio.is_net_short(self.config.instrument_id)):
            self._pending_target = None
            return
        if not self._rebalance(target, close):
            self._pending_target = None if target == self._sizing_rejected_target else target
            return
        self._desired = target
        self._pending_target = None

    def _rebalance(self, desired: int, close: float) -> bool:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            return True
        if desired == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            if not is_long:
                return self._enter(OrderSide.BUY, close)
            return True
        if desired == -1:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            if not is_short:
                return self._enter(OrderSide.SELL, close)
            return True
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _cancel_stale_entries(self, target: int) -> bool:
        """按最新目标撤过期开仓单；平仓单继续等待其异步结果。"""
        instrument_id = self.config.instrument_id
        target_side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        cancel_requested = False
        seen_orders: set[int] = set()
        for order in [*open_orders, *inflight]:
            if id(order) in seen_orders:
                continue
            seen_orders.add(id(order))
            if order.is_reduce_only:
                continue
            stale = (target_side is None or order.side != target_side
                     or (target == 1 and is_short) or (target == -1 and is_long)
                     or (target == 1 and is_long) or (target == -1 and is_short))
            if stale and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
                cancel_requested = True
        return cancel_requested

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            # 仅 sizing 拒绝封锁当前目标，不影响 reduce-only 退出和异步拒单收敛。
            self._sizing_rejected_target = 1 if side == OrderSide.BUY else -1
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
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-123-reversal-confluence-stance",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-confluence-stance",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._ohlc4.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._reversal_pos = 0
        self._confluence.reset()
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None

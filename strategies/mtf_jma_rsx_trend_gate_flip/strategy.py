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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-jma-rsx-trend-gate-flip"
MIN_STOP_LOSS_PCT = 0.1


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _DrexelJma:
    def __init__(self, length: int) -> None:
        beta = 0.45 * (length - 1) / (0.45 * (length - 1) + 2)
        self.alpha = beta
        self.one_minus_alpha = 1.0 - beta
        self.one_minus_beta = 1.0 - beta
        self.tmp0: float | None = None
        self.tmp1: float | None = None
        self.tmp3: float | None = None
        self.tmp4 = 0.0

    def update(self, src: float) -> float:
        if self.tmp0 is None:
            self.tmp0 = src
            self.tmp1 = 0.0
            self.tmp3 = 0.0
            self.tmp4 = src
            return src
        tmp0 = self.one_minus_alpha * src + self.alpha * self.tmp0
        beta = 1.0 - self.one_minus_beta
        tmp1 = (src - tmp0) * self.one_minus_beta + beta * (self.tmp1 or 0.0)
        tmp2 = tmp0 + tmp1
        tmp3 = (tmp2 - self.tmp4) * (self.one_minus_alpha ** 2) + (self.alpha ** 2) * (self.tmp3 or 0.0)
        self.tmp4 += tmp3
        self.tmp0, self.tmp1, self.tmp3 = tmp0, tmp1, tmp3
        return self.tmp4

    def reset(self) -> None:
        self.tmp0 = None
        self.tmp1 = None
        self.tmp3 = None
        self.tmp4 = 0.0


class _Rsx:
    def __init__(self, length: int) -> None:
        self.length = length
        self.f90_ = 0.0
        self.f88 = 5.0
        self.f28 = 0.0
        self.f30 = 0.0
        self.f38 = 0.0
        self.f40 = 0.0
        self.f48 = 0.0
        self.f50 = 0.0
        self.f58 = 0.0
        self.f60 = 0.0
        self.f68 = 0.0
        self.f70 = 0.0
        self.f78 = 0.0
        self.f80 = 0.0
        self.f8_prev: float | None = None

    def update(self, src: float) -> float:
        if self.f90_ == 0.0:
            f90_ = 1.0
        elif self.f88 <= self.f90_:
            f90_ = self.f88 + 1.0
        else:
            f90_ = self.f90_ + 1.0
        if self.f90_ == 0.0 and self.length - 1 >= 5:
            f88 = float(self.length - 1)
        else:
            f88 = 5.0
        f8 = 100.0 * src
        f18 = 3.0 / (self.length + 2.0)
        f20 = 1.0 - f18
        f10 = self.f8_prev if self.f8_prev is not None else f8
        v8 = f8 - f10
        f28 = f20 * self.f28 + f18 * v8
        f30 = f18 * f28 + f20 * self.f30
        v_c = f28 * 1.5 - f30 * 0.5
        f38 = f20 * self.f38 + f18 * v_c
        f40 = f18 * f38 + f20 * self.f40
        v10 = f38 * 1.5 - f40 * 0.5
        f48 = f20 * self.f48 + f18 * v10
        f50 = f18 * f48 + f20 * self.f50
        v14 = f48 * 1.5 - f50 * 0.5
        f58 = f20 * self.f58 + f18 * abs(v8)
        f60 = f18 * f58 + f20 * self.f60
        v18 = f58 * 1.5 - f60 * 0.5
        f68 = f20 * self.f68 + f18 * v18
        f70 = f18 * f68 + f20 * self.f70
        v1c = f68 * 1.5 - f70 * 0.5
        f78 = f20 * self.f78 + f18 * v1c
        f80 = f18 * f78 + f20 * self.f80
        v20 = f78 * 1.5 - f80 * 0.5
        f0 = 1.0 if f88 >= f90_ and f8 != f10 else 0.0
        f90 = 0.0 if f88 == f90_ and f0 == 0.0 else f90_
        if f88 < f90 and v20 > 1e-10:
            v4 = (v14 / v20 + 1.0) * 50.0
        else:
            v4 = 50.0
        if v4 > 100.0:
            v4 = 100.0
        elif v4 < 0.0:
            v4 = 0.0
        self.f90_, self.f88 = f90_, f88
        self.f28, self.f30 = f28, f30
        self.f38, self.f40 = f38, f40
        self.f48, self.f50 = f48, f50
        self.f58, self.f60 = f58, f60
        self.f68, self.f70 = f68, f70
        self.f78, self.f80 = f78, f80
        self.f8_prev = f8
        return v4 - 50.0

    def reset(self) -> None:
        self.f90_ = 0.0
        self.f88 = 5.0
        self.f28 = 0.0
        self.f30 = 0.0
        self.f38 = 0.0
        self.f40 = 0.0
        self.f48 = 0.0
        self.f50 = 0.0
        self.f58 = 0.0
        self.f60 = 0.0
        self.f68 = 0.0
        self.f70 = 0.0
        self.f78 = 0.0
        self.f80 = 0.0
        self.f8_prev = None


class _TrendFeed:
    """Drexel JMA/RSX/TEMA trend engine for one bar stream."""

    def __init__(self, length1: int, length2: int, trend_ratio_sma: int) -> None:
        self.length1 = length1
        self.length2 = length2
        b = 0.7
        self.c2 = 3 * b * b + 3 * b * b * b
        self.c4 = 1 + 3 * b + b * b * b + 3 * b * b
        self._rsx_len = 9
        self._ema_a: float | None = None
        self._ema_a2: float | None = None
        self._jma_chain: list[_DrexelJma] = [_DrexelJma(length1) for _ in range(6)]
        self._jma_alt: list[_DrexelJma] = [_DrexelJma(length1) for _ in range(3)]
        self._jma_len2 = _DrexelJma(length2)
        self._rsx_instances = [_Rsx(self._rsx_len) for _ in range(10)]
        self._rsx24 = _Rsx(24)
        self._rsx24_jma = _Rsx(24)
        self._jma24 = _DrexelJma(24)
        self._rsx48 = _Rsx(48)
        self._rsx48_jma = _Rsx(48)
        self._jma48 = _DrexelJma(48)
        self._rsx96 = _Rsx(96)
        self._rsx96_jma = _Rsx(96)
        self._jma96 = _DrexelJma(96)
        self._trend1_history: deque[float] = deque(maxlen=trend_ratio_sma)
        self.trend = 0.0
        self.trend2 = 0.0
        self.trend3 = 0.0
        self.initialized = False

    def update(self, open_px: float, high: float, low: float) -> None:
        ema_a = _ema_next(self._ema_a, open_px, self.length2)
        self._ema_a = ema_a
        ema_a2 = _ema_next(self._ema_a2, ema_a, self.length2)
        self._ema_a2 = ema_a2
        dema = 2.0 * ema_a - ema_a2

        xe1 = self._jma_chain[0].update(open_px)
        xe2 = self._jma_chain[1].update(xe1)
        xe3 = self._jma_chain[2].update(xe2)
        xe4 = self._jma_chain[3].update(xe3)
        xe5 = self._jma_chain[4].update(xe4)
        xe6 = self._jma_chain[5].update(xe5)
        b = 0.7
        c1 = -b * b * b
        c3 = -6 * b * b - 3 * b - 3 * b * b * b
        tema = c1 * xe6 + self.c2 * xe5 + c3 * xe4 + self.c4 * xe3
        trend1_ratio = tema / dema if dema != 0.0 else 1.0
        self._trend1_history.append(trend1_ratio)

        rsx_vals = [self._rsx_instances[i].update(open_px) for i in range(10)]
        a, b1, c, d, e, f, g, h, i, j = rsx_vals
        trend1_scalar = ((a - b1) + (c - d) + (e - f) + (g - h) + (i - j)) / 10.0

        b_const = 0.7
        if trend1_scalar > 0.0:
            # Pine ``avg(a,b,c4,c2)`` uses TEMA constant ``b=0.7``, not RSX ``b1``.
            self.trend = (a + b_const + self.c4 + self.c2) / 4.0
            self.trend2 = (d + e + self.c2 + c1) / 4.0
            self.trend3 = (d + e + self.c2 + c1) / 4.0
        elif trend1_scalar == 0.0:
            self.trend = high
            self.trend2 = high
            self.trend3 = low
        else:
            j24 = self._jma24.update(open_px)
            r24a = self._rsx24.update(open_px)
            r24b = self._rsx24_jma.update(j24)
            self.trend = (r24a + j24 + r24b) / 3.0
            j48 = self._jma48.update(open_px)
            r48a = self._rsx48.update(open_px)
            r48b = self._rsx48_jma.update(j48)
            self.trend2 = (r48a + j48 + r48b) / 3.0
            j96 = self._jma96.update(open_px)
            r96a = self._rsx96.update(open_px)
            r96b = self._rsx96_jma.update(j96)
            self.trend3 = (r96a + j96 + r96b) / 3.0

        self.initialized = len(self._trend1_history) >= 5

    def reset(self) -> None:
        self._ema_a = None
        self._ema_a2 = None
        for j in self._jma_chain:
            j.reset()
        for j in self._jma_alt:
            j.reset()
        self._jma_len2.reset()
        for r in self._rsx_instances:
            r.reset()
        self._rsx24.reset()
        self._rsx24_jma.reset()
        self._jma24.reset()
        self._rsx48.reset()
        self._rsx48_jma.reset()
        self._jma48.reset()
        self._rsx96.reset()
        self._rsx96_jma.reset()
        self._jma96.reset()
        self._trend1_history.clear()
        self.trend = 0.0
        self.trend2 = 0.0
        self.trend3 = 0.0
        self.initialized = False


class MtfJmaRsxTrendGateFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    m15_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    m30_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    h1_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    h2_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    d1_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    jma_length1: PositiveInt = 7
    jma_length2: PositiveInt = 9
    trend_ratio_sma_length: PositiveInt = 1000
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfJmaRsxTrendGateFlip(Strategy):
    """MTF JMA/RSX trend divergence gate entries.

    FMZ index 4110 (多时间轴均线系统交易策略Multi-Timeframe-Moving-Average-System-Trading-Strategy.md).
    Long on ``trend3==Trend33``; close long on ``trend2==Trend11``; short on ``y1``; close
    short on ``x1``. Aggregates 15m–daily ``request.security`` feeds. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``. Review 2026-08-18: positive-branch ``trend`` uses Pine ``b=0.7``;
    negative-branch ``rsx(jma(...))`` uses a dedicated RSX state per series.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    source defines no loss exit; a percent stop from the actual average entry
    (``stop_loss_pct``) is checked on completed signal bars and latches: cancel open
    orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MtfJmaRsxTrendGateFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._feed_types: dict[BarType, str] = {}
        bar_types = {
            "m15": _derive_bar_type(config.instrument_id, config.m15_bar_spec),
            "m30": _derive_bar_type(config.instrument_id, config.m30_bar_spec),
            "h1": _derive_bar_type(config.instrument_id, config.h1_bar_spec),
            "h2": _derive_bar_type(config.instrument_id, config.h2_bar_spec),
            "h4": config.bar_type,
            "d1": _derive_bar_type(config.instrument_id, config.d1_bar_spec),
        }
        self._feeds: dict[str, _TrendFeed] = {}
        for key, bar_type in bar_types.items():
            self._feed_types[bar_type] = key
            self._feeds[key] = _TrendFeed(
                int(config.jma_length1),
                int(config.jma_length2),
                int(config.trend_ratio_sma_length),
            )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in self._feed_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        key = self._feed_types.get(data.bar_type)
        if key is None:
            return
        self._feeds[key].update(
            data.open.as_double(),
            data.high.as_double(),
            data.low.as_double(),
        )
        if data.bar_type == self.signal_bar_type:
            self._evaluate_signals(trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        key = self._feed_types.get(bar.bar_type)
        if key is not None and bar.bar_type != self.signal_bar_type:
            self._feeds[key].update(
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
            )
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"] and signals["short"]:
            # The source enters long then short on the same bar (net flat): flatten only.
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        # close_long == short signal and close_short == long signal: a reversal.
        if signals["long"] and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signals["short"] and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self, bar: Bar) -> dict[str, bool] | None:
        self._feeds["h4"].update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
        )
        return self._evaluate_signals(trade=True)

    def _evaluate_signals(self, *, trade: bool) -> dict[str, bool] | None:
        if not all(self._feeds[k].initialized for k in ("m15", "m30", "h1", "h2", "h4", "d1")):
            return None
        m15, m30, h1, h2, h4, d1 = (
            self._feeds["m15"],
            self._feeds["m30"],
            self._feeds["h1"],
            self._feeds["h2"],
            self._feeds["h4"],
            self._feeds["d1"],
        )
        trend11 = (
            (m15.trend - m15.trend2)
            + (m30.trend - m30.trend2)
            + (h1.trend - h1.trend2)
            + (h2.trend - h2.trend2)
            + (h4.trend - h4.trend2)
            + d1.trend2
        )
        inner_min = min(min(m15.trend3, m30.trend3), min(h1.trend3, h2.trend3))
        trend33 = max(min(inner_min, h4.trend3), d1.trend3)
        x1 = h4.trend3 == trend33
        y1 = h4.trend2 == trend11
        if not trade:
            return None
        return {
            "long": x1,
            "short": y1,
            "close_long": y1,
            "close_short": x1,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in self._feed_types:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for feed in self._feeds.values():
            feed.reset()

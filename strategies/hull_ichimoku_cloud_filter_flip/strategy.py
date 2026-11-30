from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


STRATEGY_SLUG = "hull-ichimoku-cloud-filter-flip"


class HullIchimokuCloudFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 12
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 24
    senkou_b_period: PositiveInt = 51
    displacement: PositiveInt = 24
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HullIchimokuCloudFilterFlip(Strategy):
    """Double-Hull diff stance with Ichimoku cloud filters and signal closes.

    FMZ index 4358 (威廉双指数移动平均线与一目均衡图策略Williams-Double-Exponential-Moving-Average-and-Ichimoku-Kinkou-Hyo-Strategy.md).
    Executable Pine compares ``n1`` vs lagged ``n2`` from WMA(diff) Hull construction;
    long when ``n1>n2`` with price above cloud/chikou and TK filter; symmetric short;
    ``strategy.close`` on weakening stance. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a signal bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HullIchimokuCloudFilterFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        keh = int(config.hull_period)
        disp = int(config.displacement)
        history = max(keh * 4, int(config.senkou_b_period) + disp + 5)
        self._closes: deque[float] = deque(maxlen=history)
        self._lagged_closes: deque[float] = deque(maxlen=history)
        sqrt_keh = max(1, round(math.sqrt(keh)))
        self._diff_hist: deque[float] = deque(maxlen=sqrt_keh + 2)
        self._lagged_diff_hist: deque[float] = deque(maxlen=sqrt_keh + 2)
        self._chikou_closes: deque[float] = deque(maxlen=disp + 1)
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        self._senkou_a_hist: deque[float] = deque(maxlen=disp + 2)
        self._senkou_b_hist: deque[float] = deque(maxlen=disp + 2)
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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        in_position = self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=self.portfolio.is_net_long(iid),
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if state is None or self._has_pending():
            return
        (
            n1,
            n2,
            tenkan,
            kijun,
            chikou,
            span_h,
            span_l,
            close,
        ) = state
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        bull_hull = n1 > n2
        bear_hull = n1 < n2

        long_condition = (
            bull_hull
            and close > n2
            and chikou is not None
            and close > chikou
            and span_h is not None
            and close > span_h
            and (tenkan > kijun or close > kijun)
        )
        short_condition = (
            bear_hull
            and close < n2
            and chikou is not None
            and close < chikou
            and span_l is not None
            and close < span_l
            and (tenkan < kijun or close < kijun)
        )
        close_long = is_long and bear_hull and close < n2 and (
            tenkan < kijun or close < tenkan or close < kijun or (span_l is not None and close < span_l)
        )
        close_short = is_short and bull_hull and close > n2 and (
            tenkan > kijun or close > tenkan or close > kijun or (span_h is not None and close > span_h)
        )

        if long_condition:
            if is_short:
                # Close first; open only once actually flat with nothing pending.
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(iid, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_condition:
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(iid, reduce_only=True)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
        elif close_long and is_long:
            self.close_all_positions(iid, reduce_only=True)
        elif close_short and is_short:
            self.close_all_positions(iid, reduce_only=True)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Stop is rebuilt from the cached average entry each bar, so it survives restarts."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _hull_diff(self, closes: deque[float], diff_hist: deque[float]) -> float | None:
        keh = int(self.config.hull_period)
        half = max(1, round(keh / 2))
        sqrt_keh = max(1, round(math.sqrt(keh)))
        n2ma_half = _wma(closes, half)
        nma = _wma(closes, keh)
        if n2ma_half is None or nma is None:
            return None
        diff = 2.0 * n2ma_half - nma
        diff_hist.append(diff)
        return _wma(diff_hist, sqrt_keh)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, float, float, float, float | None, float | None, float | None, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._closes:
            self._lagged_closes.append(self._closes[-1])
        self._closes.append(close)
        self._chikou_closes.append(close)
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        if not self._tenkan.initialized or not self._kijun.initialized or not self._senkou_b.initialized:
            return None

        n1 = self._hull_diff(self._closes, self._diff_hist)
        n2 = self._hull_diff(self._lagged_closes, self._lagged_diff_hist)
        if n1 is None or n2 is None:
            return None

        tenkan = self._tenkan.value
        kijun = self._kijun.value
        senkou_b = self._senkou_b.value
        assert tenkan is not None and kijun is not None and senkou_b is not None
        senkou_a = (tenkan + kijun) / 2.0
        self._senkou_a_hist.append(senkou_a)
        self._senkou_b_hist.append(senkou_b)

        disp = int(self.config.displacement)
        span_h = None
        span_l = None
        if len(self._senkou_a_hist) >= disp and len(self._senkou_b_hist) >= disp:
            a_lag = self._senkou_a_hist[-disp]
            b_lag = self._senkou_b_hist[-disp]
            span_h = max(a_lag, b_lag)
            span_l = min(a_lag, b_lag)

        chikou = None
        if len(self._chikou_closes) >= disp:
            chikou = self._chikou_closes[-disp]

        if not trade:
            return n1, n2, tenkan, kijun, chikou, span_h, span_l, close
        return n1, n2, tenkan, kijun, chikou, span_h, span_l, close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lagged_closes.clear()
        self._diff_hist.clear()
        self._lagged_diff_hist.clear()
        self._chikou_closes.clear()
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._senkou_a_hist.clear()
        self._senkou_b_hist.clear()
        self._exit_pending = False
        self._deferred_entry = None

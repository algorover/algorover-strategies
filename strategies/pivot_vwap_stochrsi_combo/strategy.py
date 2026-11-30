from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "pivot-vwap-stochrsi-combo"


def fibonacci_pivots(high: float, low: float, close: float) -> tuple[float, float, float, float, float, float, float]:
    pivot = (high + low + close) / 3.0
    rng = high - low
    r1 = pivot + 0.382 * rng
    r2 = pivot + 0.618 * rng
    r3 = pivot + rng
    s1 = pivot - 0.382 * rng
    s2 = pivot - 0.618 * rng
    s3 = pivot - rng
    return pivot, s1, s2, s3, r1, r2, r3


def pivot_crossed_up(low: float, close: float, pivot: float, s1: float, s2: float, s3: float) -> bool:
    levels = (s3, s2, s1, pivot)
    return any(low < level and close > level for level in levels)


def pivot_crossed_down(high: float, close: float, pivot: float, s1: float, s2: float, s3: float) -> bool:
    levels = (s3, s2, s1, pivot)
    return any(high > level and close < level for level in levels)


class PivotVwapStochrsiComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    take_profit_pct: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotVwapStochrsiCombo(Strategy):
    """Fibonacci pivot + daily VWAP + StochRSI triple-confirm entries.

    FMZ index 3287 (Multi-indicator-Decision-Based-Short-Term-Trend-Strategy.md).
    EmperorBTC VWAP strategy: prior-bar StochRSI+VWAP alignment, pivot cross,
    and two green/red candles. Percent take-profit on close. Prior-day HLC
    pivots via daily aggregation on ``1-HOUR-LAST-EXTERNAL``. Backtest date
    window inputs are omitted (catalog window applies). Pine pyramiding=1 keeps
    a single netting position.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A signal that
    needs the current position closed first (opposite side, or a take-profit on
    the same bar) closes reduce-only and opens only once flat with nothing
    pending. The source has no loss exit, so ``stop_loss_pct`` closes when a
    completed bar breaches that distance from the actual average entry (also
    after a restart); a net position without a strategy position record is
    closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotVwapStochrsiComboConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_length))
        self._k_raw: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_vals: deque[float] = deque(maxlen=int(config.smooth_d) + 2)
        self._day_key: int | None = None
        self._day_high = 0.0
        self._day_low = 0.0
        self._day_close = 0.0
        self._prev_day_hlc: tuple[float, float, float] | None = None
        self._vwap_num = 0.0
        self._vwap_den = 0.0
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._prev_srsi_sticky_up = False
        self._prev_srsi_sticky_down = False
        self._prev_vwap_sticky_up = False
        self._prev_vwap_sticky_down = False
        self._prev_pivot_up = False
        self._prev_pivot_down = False
        self._prev_k: float | None = None
        self._prev_d: float | None = None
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0

        day_key = self._utc_day(bar.ts_event)
        if self._day_key is None:
            self._day_key = day_key
            self._day_high, self._day_low, self._day_close = high, low, close
        elif day_key != self._day_key:
            self._prev_day_hlc = (self._day_high, self._day_low, self._day_close)
            self._day_key = day_key
            self._day_high, self._day_low, self._day_close = high, low, close
            self._vwap_num = ohlc4 * volume
            self._vwap_den = volume
        else:
            self._day_high = max(self._day_high, high)
            self._day_low = min(self._day_low, low)
            self._day_close = close
            self._vwap_num += ohlc4 * volume
            self._vwap_den += volume

        vwap_value = self._vwap_num / self._vwap_den if self._vwap_den > 0.0 else close
        vwap_cross_up = low < vwap_value < high and close > open_
        vwap_cross_down = low < vwap_value < high and close < open_

        self.rsi.update_raw(close)
        k = d = None
        if self.rsi.initialized:
            self._rsi_hist.append(float(self.rsi.value))
            if len(self._rsi_hist) >= int(self.config.stoch_length):
                window = list(self._rsi_hist)[-int(self.config.stoch_length) :]
                lo = min(window)
                hi = max(window)
                raw = 0.0 if hi == lo else 100.0 * (float(self.rsi.value) - lo) / (hi - lo)
                self._k_raw.append(raw)
                if self._k_raw:
                    k = sum(self._k_raw) / len(self._k_raw)
                    self._k_vals.append(k)
                if len(self._k_vals) >= int(self.config.smooth_d):
                    d = sum(list(self._k_vals)[-int(self.config.smooth_d) :]) / int(self.config.smooth_d)

        srsi_cross_up = False
        srsi_cross_down = False
        if self._prev_k is not None and self._prev_d is not None and k is not None and d is not None:
            srsi_cross_up = self._prev_k < self._prev_d and k > d
            srsi_cross_down = self._prev_k > self._prev_d and k < d

        pivot_up = pivot_down = False
        if self._prev_day_hlc is not None:
            dh, dl, dc = self._prev_day_hlc
            pivot, s1, s2, s3, _, _, _ = fibonacci_pivots(dh, dl, dc)
            pivot_up = pivot_crossed_up(low, close, pivot, s1, s2, s3)
            pivot_down = pivot_crossed_down(high, close, pivot, s1, s2, s3)

        srsi_sticky_up = srsi_cross_up or self._prev_srsi_sticky_up
        vwap_sticky_up = vwap_cross_up or self._prev_vwap_sticky_up
        srsi_sticky_down = srsi_cross_down or self._prev_srsi_sticky_down
        vwap_sticky_down = vwap_cross_down or self._prev_vwap_sticky_down

        long_cond = (
            self._prev_open is not None
            and self._prev_srsi_sticky_up
            and self._prev_vwap_sticky_up
            and self._prev_pivot_up
            and self._prev_close > self._prev_open
            and close > open_
        )
        short_cond = (
            self._prev_open is not None
            and self._prev_srsi_sticky_down
            and self._prev_vwap_sticky_down
            and self._prev_pivot_down
            and self._prev_close < self._prev_open
            and close < open_
        )

        if trade:
            self._trade(high, low, close, long_cond=long_cond, short_cond=short_cond)

        self._prev_open = open_
        self._prev_close = close
        self._prev_srsi_sticky_up = srsi_sticky_up
        self._prev_vwap_sticky_up = vwap_sticky_up
        self._prev_srsi_sticky_down = srsi_sticky_down
        self._prev_vwap_sticky_down = vwap_sticky_down
        self._prev_pivot_up = pivot_up
        self._prev_pivot_down = pivot_down
        if k is not None:
            self._prev_k = k
        if d is not None:
            self._prev_d = d

    def _trade(self, high: float, low: float, close: float, *, long_cond: bool, short_cond: bool) -> None:
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        take_profit = False
        entry = self._average_entry()
        if is_long and entry is not None:
            take_profit = close > entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        elif is_short and entry is not None:
            take_profit = close < entry * (1.0 - float(self.config.take_profit_pct) / 100.0)
        if take_profit:
            is_long = is_short = False

        side: OrderSide | None = None
        if long_cond and self.config.allow_long:
            if not is_long:
                side = OrderSide.BUY
        elif short_cond and self.config.allow_short:
            if not is_short:
                side = OrderSide.SELL

        needs_close = take_profit or (side == OrderSide.BUY and is_short) or (
            side == OrderSide.SELL and is_long
        )
        if side is not None and needs_close:
            self._flip(side, close)
        elif side is not None:
            self._enter(side, close)
        elif needs_close:
            self.close_all_positions(instrument_id, reduce_only=True)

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
        """Close the current position first; open only once actually flat."""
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

    def _utc_day(self, ts_ns: int) -> int:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        return dt.year * 10000 + dt.month * 100 + dt.day

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self.rsi.reset()
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._k_vals.clear()
        self._day_key = None
        self._prev_day_hlc = None
        self._vwap_num = self._vwap_den = 0.0
        self._prev_srsi_sticky_up = self._prev_srsi_sticky_down = False
        self._prev_vwap_sticky_up = self._prev_vwap_sticky_down = False
        self._prev_pivot_up = self._prev_pivot_down = False
        self._prev_k = self._prev_d = None
        self._exit_pending = False
        self._deferred_entry = None

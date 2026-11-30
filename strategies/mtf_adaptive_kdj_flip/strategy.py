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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-adaptive-kdj-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _KdjFeed:
    def __init__(self, atr_length: int = 14) -> None:
        self._atr = _WilderAtr(atr_length)
        self._highs: deque[float] = deque(maxlen=20)
        self._lows: deque[float] = deque(maxlen=20)
        self._closes: deque[float] = deque(maxlen=20)
        self._rsv_hist: deque[float] = deque(maxlen=4)
        self._k_hist: deque[float] = deque(maxlen=4)
        self.k = 0.0
        self.d = 0.0
        self.j = 0.0
        self._ready = False

    def _swing_length(self, close: float) -> int:
        atr_val = self._atr.value
        if atr_val is None or close == 0.0:
            return 9
        volatility = atr_val / close
        if volatility > 0.03:
            return 3
        if volatility > 0.002:
            return 14
        return 15

    def update(self, high: float, low: float, close: float) -> None:
        self._atr.update(high, low, close)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        length = self._swing_length(close)
        if len(self._highs) < length:
            return
        window_high = max(list(self._highs)[-length:])
        window_low = min(list(self._lows)[-length:])
        span = window_high - window_low
        rsv = 50.0 if span == 0.0 else 100.0 * (close - window_low) / span
        self._rsv_hist.append(rsv)
        if len(self._rsv_hist) < 3:
            return
        self.k = sum(list(self._rsv_hist)[-3:]) / 3.0
        self._k_hist.append(self.k)
        if len(self._k_hist) < 3:
            return
        self.d = sum(list(self._k_hist)[-3:]) / 3.0
        self.j = 3.0 * self.k - 2.0 * self.d
        self._ready = True

    @property
    def ready(self) -> bool:
        return self._ready


class MtfAdaptiveKdjFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tf1_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    tf2_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    tf3_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    weight_tf1: PositiveFloat = 0.5
    weight_tf2: PositiveFloat = 0.33
    smoothing_length: PositiveInt = 5
    trend_length: PositiveInt = 40
    atr_trail_length: PositiveInt = 12
    atr_trail_mult: PositiveFloat = 2.5
    long_stop_pct: PositiveFloat = 0.0028
    short_stop_pct: PositiveFloat = 0.0028
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfAdaptiveKdjFlip(Strategy):
    """Weighted multi-TF adaptive KDJ oscillator flip with ATR trail exits.

    FMZ index 4306 (Multi-Timeframe-Adaptive-Dynamic-KDJ-Indicator-Strategy.md).
    Volatility-based KDJ lengths on 1m/5m/15m feeds, weighted and EMA-smoothed on the
    chart bar; primary/anticipated cross entries gated by smoothAvgTotal extremes; ATR
    trailing stop plus percent stop from bar open. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; Pine TFs ``1``/``5``/``15`` unchanged.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A reversal closes the open side reduce-only
    first and opens only in ``on_position_closed`` once flat with nothing pending. The
    percent stop and ATR trail are kept; stop exits latch until flat with nothing pending.
    When the percent stop is missing (e.g. after a restart) it is rebuilt from the actual
    average entry with the preset percent; a net position without a strategy position
    record is closed.
    """

    def __init__(self, config: MtfAdaptiveKdjFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not (0.0001 <= config.long_stop_pct < 1.0 and 0.0001 <= config.short_stop_pct < 1.0):
            raise ValueError("long_stop_pct/short_stop_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.tf1_bar_type = BarType.from_str(f"{config.instrument_id}-{config.tf1_bar_spec}")
        self.tf2_bar_type = BarType.from_str(f"{config.instrument_id}-{config.tf2_bar_spec}")
        self.tf3_bar_type = BarType.from_str(f"{config.instrument_id}-{config.tf3_bar_spec}")
        self._tf1 = _KdjFeed()
        self._tf2 = _KdjFeed()
        self._tf3 = _KdjFeed()
        self._smooth_k = ExponentialMovingAverage(int(config.smoothing_length))
        self._smooth_d = ExponentialMovingAverage(int(config.smoothing_length))
        self._smooth_j = ExponentialMovingAverage(int(config.smoothing_length))
        self._smooth_total = ExponentialMovingAverage(int(config.smoothing_length))
        self._trend_sma = SimpleMovingAverage(int(config.trend_length))
        self._atr_trail = _WilderAtr(int(config.atr_trail_length))
        self._prev_smooth_k: float | None = None
        self._prev_smooth_d: float | None = None
        self._trail_stop = 0.0
        self._fixed_stop = 0.0
        self._weight_tf3 = 1.0 - float(config.weight_tf1) - float(config.weight_tf2)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.tf1_bar_type,
            self.tf2_bar_type,
            self.tf3_bar_type,
        ):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.tf1_bar_type:
            self._tf1.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
        elif data.bar_type == self.tf2_bar_type:
            self._tf2.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
        elif data.bar_type == self.tf3_bar_type:
            self._tf3.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.tf1_bar_type:
            self._tf1.update(
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
            )
            return
        if bar.bar_type == self.tf2_bar_type:
            self._tf2.update(
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
            )
            return
        if bar.bar_type == self.tf3_bar_type:
            self._tf3.update(
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
            )
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position:
            atr_val = self._atr_trail.update(high, low, close)
            if atr_val is not None:
                trail_dist = atr_val * float(self.config.atr_trail_mult)
                if is_long:
                    candidate = close - trail_dist
                    self._trail_stop = (
                        candidate if self._trail_stop == 0.0 else max(self._trail_stop, candidate)
                    )
                else:
                    candidate = close + trail_dist
                    self._trail_stop = (
                        candidate if self._trail_stop == 0.0 else min(self._trail_stop, candidate)
                    )
            exit_hit = self._exit_hit(long=is_long, high=high, low=low)
            if exit_hit:
                self._clear_stops()
                is_long = is_short = False

        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                if not self._has_pending():
                    # Keep the source indicator path: it advances whenever nothing is pending.
                    self._advance(bar, trade=False)
                return
            is_long = is_short = False

        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        if signals["long"] and not is_long:
            self._arm_stops(open_, long=True)
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            self._arm_stops(open_, long=False)
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _feeds_ready(self) -> bool:
        return self._tf1.ready and self._tf2.ready and self._tf3.ready

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        if not self._feeds_ready():
            return None

        w1 = float(self.config.weight_tf1)
        w2 = float(self.config.weight_tf2)
        w3 = self._weight_tf3
        avg_k = self._tf1.k * w1 + self._tf2.k * w2 + self._tf3.k * w3
        avg_d = self._tf1.d * w1 + self._tf2.d * w2 + self._tf3.d * w3
        avg_j = self._tf1.j * w1 + self._tf2.j * w2 + self._tf3.j * w3
        avg_total_raw = (avg_k + avg_d + avg_j) / 3.0

        self._smooth_k.update_raw(avg_k)
        self._smooth_d.update_raw(avg_d)
        self._smooth_j.update_raw(avg_j)
        self._smooth_total.update_raw(avg_total_raw)
        self._trend_sma.update_raw(float(self._smooth_total.value))

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr_trail.update(high, low, close)

        if not (
            self._smooth_k.initialized
            and self._smooth_d.initialized
            and self._smooth_j.initialized
            and self._smooth_total.initialized
            and self._trend_sma.initialized
        ):
            return None

        smooth_k = float(self._smooth_k.value)
        smooth_d = float(self._smooth_d.value)
        smooth_j = float(self._smooth_j.value)
        smooth_total = float(self._smooth_total.value)
        trend_avg = float(self._trend_sma.value)

        prev_k = self._prev_smooth_k
        prev_d = self._prev_smooth_d
        self._prev_smooth_k = smooth_k
        self._prev_smooth_d = smooth_d

        if not trade or prev_k is None or prev_d is None:
            return None

        is_uptrend = trend_avg > 60.0
        is_downtrend = trend_avg < 40.0
        buy_level = 40.0 if is_uptrend else 15.0 if is_downtrend else 25.0
        sell_level = 85.0 if is_uptrend else 60.0 if is_downtrend else 75.0

        buy_signal = smooth_j < buy_level and _crossed_over(prev_k, prev_d, smooth_k, smooth_d)
        sell_signal = smooth_j > sell_level and _crossed_under(prev_k, prev_d, smooth_k, smooth_d)
        anticipate_buy = (
            (smooth_k - prev_k) > 0.0
            and (smooth_d - prev_d) < 0.0
            and abs(smooth_k - smooth_d) < 5.0
        )
        anticipate_sell = (
            (smooth_k - prev_k) < 0.0
            and (smooth_d - prev_d) > 0.0
            and abs(smooth_k - smooth_d) < 5.0
        )

        long_entry = (buy_signal or anticipate_buy) and smooth_total < 22.0
        short_entry = (sell_signal or anticipate_sell) and smooth_total > 78.0
        return {"long": long_entry, "short": short_entry}

    def _arm_stops(self, open_: float, *, long: bool) -> None:
        self._trail_stop = 0.0
        if long:
            self._fixed_stop = open_ * (1.0 - float(self.config.long_stop_pct))
        else:
            self._fixed_stop = open_ * (1.0 + float(self.config.short_stop_pct))

    def _exit_hit(self, *, long: bool, high: float, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._fixed_stop <= 0.0:
            # Missing stop state (e.g. restart): rebuild from the actual average entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            if long:
                self._fixed_stop = entry * (1.0 - float(self.config.long_stop_pct))
            else:
                self._fixed_stop = entry * (1.0 + float(self.config.short_stop_pct))
        if long:
            if self._fixed_stop > 0.0 and low <= self._fixed_stop:
                return True
            return self._trail_stop > 0.0 and low <= self._trail_stop
        if self._fixed_stop > 0.0 and high >= self._fixed_stop:
            return True
        return self._trail_stop > 0.0 and high >= self._trail_stop

    def _clear_stops(self) -> None:
        self._trail_stop = 0.0
        self._fixed_stop = 0.0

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        for bar_type in (
            self.signal_bar_type,
            self.tf1_bar_type,
            self.tf2_bar_type,
            self.tf3_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

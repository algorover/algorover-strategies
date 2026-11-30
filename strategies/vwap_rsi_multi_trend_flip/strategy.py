from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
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


STRATEGY_SLUG = "vwap-rsi-multi-trend-flip"


def _linreg(values: list[float]) -> float:
    count = len(values)
    if count == 0:
        return 0.0
    if count == 1:
        return values[0]
    xs = list(range(count))
    x_mean = (count - 1) / 2.0
    y_mean = sum(values) / count
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values, strict=True))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (count - 1)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _WilderRma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + sample) / self.period
        return self.value


class _RsiWilder:
    def __init__(self, period: int) -> None:
        self._up = _WilderRma(period)
        self._down = _WilderRma(period)
        self._prev: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, source: float) -> float | None:
        if self._prev is not None:
            change = source - self._prev
            up = self._up.update(max(change, 0.0))
            down = self._down.update(max(-change, 0.0))
            if up is not None and down is not None:
                if down == 0.0:
                    self.value = 100.0 if up > 0.0 else 50.0
                else:
                    self.value = 100.0 - (100.0 / (1.0 + up / down))
        self._prev = source
        return self.value


class VwapRsiMultiTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    linreg_rsi_length: PositiveInt = 100
    rsi_length: PositiveInt = 13
    linreg_rsiv_length: PositiveInt = 23
    rsiv_length: PositiveInt = 23
    long_take_profit_pct: PositiveFloat = 0.003
    short_take_profit_pct: PositiveFloat = 0.0095
    session_flatten_hour: PositiveInt = 15
    session_flatten_minute: PositiveInt = 15
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapRsiMultiTrendFlip(Strategy):
    """VWAP-RSI and VWMA-RSI multi-indicator trend flip on one-minute bars.

    FMZ index 3748 (多元趋势策略Multi-Trend-Strategy.md). Long when ``vwaprsi`` rises
    below 20 with base ``rsi`` rising; exit long on ``crossover(vwaprsi, 99.8)``.
    Short when ``rsiv`` rolls down from above 95; exit short on rsiv uptick pattern.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``. Session flatten at 15:15
    exchange-local time from Pine is mapped to UTC hour/minute checks. Copp curve
    and unused plot-only indicators are omitted.
    Review 2026-08-17: Pine ``rma`` RSI and ``vwma`` rsiv source (was SMA).
    Changelog 2026-08-17: TP via avg-entry limit simulation (market entry; bracket
    without SL unsupported in Nautilus).

    V3: ``order_fraction`` of initial capital x leverage under the Runtime exposure
    cap; reversals (and entries on a take-profit bar) close reduce-only first and open
    once flat; an added ``stop_loss_pct`` from the actual average fill latches
    reduce-only closes.
    """

    def __init__(self, config: VwapRsiMultiTrendFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        linreg_len = int(config.linreg_rsi_length)
        rsiv_linreg = int(config.linreg_rsiv_length)
        rsi_len = int(config.rsi_length)
        rsiv_len = int(config.rsiv_length)
        self._hlc3: deque[float] = deque(maxlen=linreg_len)
        self._closes: deque[float] = deque(maxlen=rsiv_linreg)
        self._rsiv_linreg_history: deque[tuple[float, float]] = deque(maxlen=rsiv_linreg)
        self._base_rsi = _RsiWilder(rsi_len)
        self._vwap_rsi = _RsiWilder(rsi_len)
        self._rsiv = _RsiWilder(rsiv_len)
        self._session_pv = 0.0
        self._session_vol = 0.0
        self._session_day: int | None = None
        self._prev_vwap_rsi: float | None = None
        self._prev_base_rsi: float | None = None
        self._rsiv_history: deque[float] = deque(maxlen=4)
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
        if self._has_pending():
            self._guard(bar)
            return
        signals = self._advance(bar, trade=True)
        if self._guard(bar) or signals is None:
            return
        long_sig, close_long, short_sig, close_short, flatten = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        was_open = is_long or is_short
        if was_open and self._take_profit_hit(high, low, is_long, is_short):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            is_short = False
        if flatten:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if close_long and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if close_short and is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if is_long or is_short:
            self._reverse(side, close)
            return
        if was_open:
            # Closed by take-profit on this bar: open the new side once flat.
            self._deferred_entry = (side, close)
            return
        self._open(side, close)

    def _guard(self, bar: Bar) -> bool:
        """V3 exit latch and loss exit; True means the bar is consumed by the exit path."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return True
        if (is_long or is_short) and self._stop_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return True
        return False

    def _session_vwap(self, hlc3: float, volume: float, ts_ns: int) -> float | None:
        dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
        day_key = dt.year * 10000 + dt.month * 100 + dt.day
        if self._session_day != day_key:
            self._session_day = day_key
            self._session_pv = 0.0
            self._session_vol = 0.0
        self._session_pv += hlc3 * volume
        self._session_vol += volume
        if self._session_vol <= 0:
            return None
        return self._session_pv / self._session_vol

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        self._hlc3.append(hlc3)
        self._closes.append(close)

        linreg_len = int(self.config.linreg_rsi_length)
        rsiv_linreg = int(self.config.linreg_rsiv_length)

        if len(self._hlc3) < linreg_len:
            return None

        linreg_src = _linreg(list(self._hlc3))
        base_rsi = self._base_rsi.update(linreg_src)
        if base_rsi is None:
            return None

        vwap_val = self._session_vwap(hlc3, volume, bar.ts_event)
        if vwap_val is None:
            return None
        vwap_rsi = self._vwap_rsi.update(vwap_val)
        if vwap_rsi is None:
            return None

        if len(self._closes) < rsiv_linreg:
            return None
        rsiv_linreg_src = _linreg(list(self._closes))
        self._rsiv_linreg_history.append((rsiv_linreg_src, volume))
        if len(self._rsiv_linreg_history) < rsiv_linreg:
            return None
        window = list(self._rsiv_linreg_history)
        vol_sum = sum(vol for _, vol in window)
        rsiv_source = (
            sum(val * vol for val, vol in window) / vol_sum
            if vol_sum > 0.0
            else rsiv_linreg_src
        )
        rsiv = self._rsiv.update(rsiv_source)
        if rsiv is None:
            return None

        prev_vwap_rsi = self._prev_vwap_rsi
        prev_base_rsi = self._prev_base_rsi
        self._prev_vwap_rsi = vwap_rsi
        self._prev_base_rsi = base_rsi

        if prev_vwap_rsi is None or prev_base_rsi is None:
            return None
        if not trade:
            return None

        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        flatten = (
            dt.hour == int(self.config.session_flatten_hour)
            and dt.minute > int(self.config.session_flatten_minute)
        )

        long_sig = vwap_rsi > prev_vwap_rsi and base_rsi > prev_base_rsi and vwap_rsi < 20.0
        close_long = crossed_over(prev_vwap_rsi, 99.8, vwap_rsi, 99.8)

        rsiv_hist = list(self._rsiv_history)
        short_sig = False
        close_short = False
        if len(rsiv_hist) >= 2:
            short_sig = rsiv > 95.0 and rsiv < rsiv_hist[-1] and rsiv_hist[-2] < rsiv_hist[-1]
            close_short = rsiv > rsiv_hist[-1] and rsiv_hist[-2] > rsiv_hist[-1]
        self._rsiv_history.append(rsiv)

        return long_sig, close_long, short_sig, close_short, flatten

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _take_profit_hit(self, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        pos = positions[0]
        avg = float(pos.avg_px_open)
        if is_long and pos.is_long:
            return high >= avg * (1.0 + float(self.config.long_take_profit_pct))
        if is_short and pos.is_short:
            return low <= avg * (1.0 - float(self.config.short_take_profit_pct))
        return False

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only first; open the new side once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (None without a record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state).

        A net position without a strategy position record exits rather than stay unprotected.
        """
        entry = self._avg_entry()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

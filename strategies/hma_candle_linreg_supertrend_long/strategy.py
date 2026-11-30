from __future__ import annotations

import math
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hma-candle-linreg-supertrend-long"


def _linreg(values: deque[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    sum_x = sum(range(n))
    seq = list(values)
    sum_y = sum(seq)
    sum_xy = sum(i * seq[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return seq[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1 - offset)


class _PineMovingAverage:
    def __init__(self, kind: str, length: int) -> None:
        self.kind = kind
        self.length = length
        self.values: deque[float] = deque(maxlen=max(length * 3, length + 4))
        self._rma: float | None = None
        self._ema: float | None = None
        self._hull_raw: deque[float] = deque(maxlen=max(length * 2, length + 4))
        self.value = 0.0
        self.initialized = False

    @staticmethod
    def _wma(values: list[float], length: int) -> float:
        window = values[-length:]
        weights = range(1, len(window) + 1)
        return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)

    def update(self, value: float) -> None:
        self.values.append(value)
        values = list(self.values)
        n = min(len(values), self.length)
        if self.kind == "SMA":
            self.value = sum(values[-n:]) / n
        elif self.kind == "RMA":
            if self._rma is None:
                self._rma = value
            else:
                self._rma = (self._rma * (self.length - 1) + value) / self.length
            self.value = self._rma
        elif self.kind == "HMA":
            half = max(1, self.length // 2)
            sqrt_len = max(1, round(math.sqrt(self.length)))
            wma_half = self._wma(values, min(len(values), half))
            wma_full = self._wma(values, n)
            hull_raw = 2.0 * wma_half - wma_full
            self._hull_raw.append(hull_raw)
            hull_values = list(self._hull_raw)
            self.value = self._wma(hull_values, min(len(hull_values), sqrt_len))
        else:
            if self._ema is None:
                self._ema = value
            else:
                self._ema = self._ema + (2.0 / (self.length + 1.0)) * (value - self._ema)
            self.value = self._ema
        self.initialized = len(self.values) >= self.length

    def reset(self) -> None:
        self.__init__(self.kind, self.length)


class HmaCandleLinregSupertrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    candle_ma_length: PositiveInt = 60
    momentum_ma_length: PositiveInt = 20
    percentile_lookback: PositiveInt = 40
    highest_percentile: PositiveFloat = 0.85
    lowest_percentile: PositiveFloat = 1.01
    bollinger_mult: PositiveFloat = 3.0
    supertrend_length: PositiveInt = 200
    supertrend_mult: PositiveFloat = 1.0
    aggressive_long: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class HmaCandleLinregSupertrendLong(Strategy):
    """HMA MA-candle momentum linreg with SMA supertrend filter (long-only).

    FMZ index 5002 (移动平均K线回归策略Moving-Average-Candle-Regression-Strategy.md).
    Executable Pine (``useVixFix=false``): HMA-smoothed OHLC, ``linreg`` colour on
    ``oClose - EMA(oClose)`` bands, entry when orange-from-red or green flip with
    ``dir>0`` from SMA(200) supertrend on raw OHLC; exit on orange ``col`` streak.
    Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-20: supertrend ``wicks=false`` uses ``oClose`` for stop trail and
    direction flips (not ``oHigh``/``oLow``).

    Managed runtime contract: the single long opening goes only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a signal
    bar low breaches the percentage below the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending; no
    entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: HmaCandleLinregSupertrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.candle_ma_length)
        st_len = int(config.supertrend_length)
        mom = int(config.momentum_ma_length)
        self._hma_open = _PineMovingAverage("HMA", lb)
        self._hma_close = _PineMovingAverage("HMA", lb)
        self._hma_high = _PineMovingAverage("HMA", lb)
        self._hma_low = _PineMovingAverage("HMA", lb)
        self._st_open = _PineMovingAverage("SMA", st_len)
        self._st_close = _PineMovingAverage("SMA", st_len)
        self._st_high = _PineMovingAverage("SMA", st_len)
        self._st_low = _PineMovingAverage("SMA", st_len)
        self._st_atr = _PineMovingAverage("SMA", st_len)
        self._mom_ema = ExponentialMovingAverage(mom)
        self._ma_diff_hist: deque[float] = deque(maxlen=mom)
        self._linreg_hist: deque[float] = deque(maxlen=mom)
        self._prev_raw_close: float | None = None
        self._prev_st_close: float | None = None
        self._prev_st_high: float | None = None
        self._prev_st_low: float | None = None
        self._long_stop_prev: float | None = None
        self._short_stop_prev: float | None = None
        self._dir = 1
        self._prev_linreg: float | None = None
        self._prev_linreg_color = "gray"
        self._prev_col = "silver"
        self._prev2_col = "silver"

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        # A long-only strategy never holds a short; treat one as unprotected and exit.
        stop_hit = in_position and (not is_long or self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        if state["exit_long"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif state["long_entry"] and not is_long:
            self._enter(close)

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _linreg_color(self, val: float, prev_val: float | None) -> str:
        if prev_val is None:
            return "gray"
        if val > prev_val:
            return "green" if val > 0.0 else "orange"
        return "lime" if val > 0.0 else "red"

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()

        self._st_open.update(open_)
        self._st_close.update(close)
        self._st_high.update(high)
        self._st_low.update(low)
        self._hma_open.update(open_)
        self._hma_close.update(close)
        self._hma_high.update(high)
        self._hma_low.update(low)

        if not all(
            m.initialized
            for m in (
                self._hma_open,
                self._hma_close,
                self._hma_high,
                self._hma_low,
                self._st_open,
                self._st_close,
                self._st_high,
                self._st_low,
            )
        ):
            return None

        o_close = self._hma_close.value
        self._mom_ema.update_raw(o_close)
        if not self._mom_ema.initialized:
            return None

        ma_diff = o_close - float(self._mom_ema.value)
        self._ma_diff_hist.append(ma_diff)
        mom_len = int(self.config.momentum_ma_length)
        if len(self._ma_diff_hist) < mom_len:
            return None

        diff_seq = list(self._ma_diff_hist)[-mom_len:]
        mid = sum(diff_seq) / mom_len
        variance = sum((x - mid) ** 2 for x in diff_seq) / mom_len
        stdev = variance**0.5
        upper_band = mid + float(self.config.bollinger_mult) * stdev
        lower_band = mid - float(self.config.bollinger_mult) * stdev

        lb = int(self.config.percentile_lookback)
        if len(self._ma_diff_hist) >= lb:
            window = list(self._ma_diff_hist)[-lb:]
            range_high = max(window) * float(self.config.highest_percentile)
            range_low = min(window) * float(self.config.lowest_percentile)
        else:
            range_high = float("inf")
            range_low = float("-inf")

        if ma_diff >= upper_band or ma_diff >= range_high:
            col = "lime"
        elif ma_diff <= lower_band or ma_diff <= range_low:
            col = "orange"
        else:
            col = "silver"

        self._linreg_hist.append(ma_diff)
        if len(self._linreg_hist) < mom_len:
            return None
        val = _linreg(self._linreg_hist, 0)
        linreg_color = self._linreg_color(val, self._prev_linreg)
        prev_linreg_color = self._prev_linreg_color

        if self._prev_st_close is None:
            self._prev_st_close = self._st_close.value
            self._prev_st_high = self._st_high.value
            self._prev_st_low = self._st_low.value
            self._prev_linreg = val
            self._prev_linreg_color = linreg_color
            self._prev2_col = self._prev_col
            self._prev_col = col
            return None

        true_range = max(self._st_high.value, self._prev_st_close) - min(
            self._st_low.value,
            self._prev_st_close,
        )
        self._st_atr.update(true_range)
        if not self._st_atr.initialized:
            self._prev_st_close = self._st_close.value
            self._prev_st_high = self._st_high.value
            self._prev_st_low = self._st_low.value
            return None

        atr = self._st_atr.value * float(self.config.supertrend_mult)
        o_close_st = self._st_close.value
        o_high_st = self._st_high.value
        o_low_st = self._st_low.value

        long_stop = o_close_st - atr
        long_stop_prev = self._long_stop_prev if self._long_stop_prev is not None else long_stop
        if self._prev_st_close > long_stop_prev:
            long_stop = max(long_stop, long_stop_prev)

        short_stop = o_close_st + atr
        short_stop_prev = self._short_stop_prev if self._short_stop_prev is not None else short_stop
        if self._prev_st_close < short_stop_prev:
            short_stop = min(short_stop, short_stop_prev)

        direction = self._dir
        if direction == -1 and o_close_st > short_stop_prev:
            direction = 1
        elif direction == 1 and o_close_st < long_stop_prev:
            direction = -1
        self._dir = direction
        self._long_stop_prev = long_stop
        self._short_stop_prev = short_stop
        self._prev_st_close = o_close_st
        self._prev_st_high = o_high_st
        self._prev_st_low = o_low_st

        reversal_entry = linreg_color == "orange" and prev_linreg_color == "red"
        aggressive_entry = (
            self.config.aggressive_long
            and linreg_color == "green"
            and prev_linreg_color != "green"
        )
        long_entry = (reversal_entry or aggressive_entry) and direction > 0

        exit_long = (
            col == "orange"
            and self._prev_col == "orange"
            and self._prev2_col == "silver"
            and (linreg_color != "green" or not self.config.aggressive_long)
        )

        self._prev2_col = self._prev_col
        self._prev_col = col
        self._prev_linreg = val
        self._prev_linreg_color = linreg_color

        if not trade:
            return None
        return {"long_entry": long_entry, "exit_long": exit_long}

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        for ma in (
            self._hma_open,
            self._hma_close,
            self._hma_high,
            self._hma_low,
            self._st_open,
            self._st_close,
            self._st_high,
            self._st_low,
            self._st_atr,
        ):
            ma.reset()
        self._mom_ema.reset()
        self._ma_diff_hist.clear()
        self._linreg_hist.clear()
        self._prev_raw_close = None
        self._prev_st_close = None
        self._prev_st_high = None
        self._prev_st_low = None
        self._long_stop_prev = None
        self._short_stop_prev = None
        self._dir = 1
        self._prev_linreg = None
        self._prev_linreg_color = "gray"
        self._prev_col = "silver"
        self._prev2_col = "silver"
        self._exit_pending = False

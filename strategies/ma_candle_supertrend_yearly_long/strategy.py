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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma-candle-supertrend-yearly-long"


class _PineMovingAverage:
    SUPPORTED = {"SMA", "EMA", "WMA", "HMA", "VWMA", "RMA"}

    def __init__(self, kind: str, length: int) -> None:
        if kind not in self.SUPPORTED:
            raise ValueError(f"Unsupported MA type: {kind}")
        self.kind = kind
        self.length = length
        self.values: deque[float] = deque(maxlen=max(length * 3, length + 4))
        self.volumes: deque[float] = deque(maxlen=length)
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

    def update(self, value: float, volume: float = 0.0) -> None:
        self.values.append(value)
        self.volumes.append(volume)
        values = list(self.values)
        n = min(len(values), self.length)

        if self.kind == "SMA":
            self.value = sum(values[-n:]) / n
        elif self.kind == "WMA":
            self.value = self._wma(values, n)
        elif self.kind == "VWMA":
            prices = values[-n:]
            vols = list(self.volumes)[-len(prices) :]
            denom = sum(vols)
            self.value = (
                sum(p * v for p, v in zip(prices, vols, strict=True)) / denom if denom else prices[-1]
            )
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


class MaCandleSupertrendYearlyLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "RMA"
    loopback_bars: PositiveInt = 20
    atr_ma_type: str = "RMA"
    atr_length: PositiveInt = 30
    atr_mult: PositiveFloat = 1.0
    use_wicks: bool = True
    d_threshold: PositiveFloat = 0.2
    r_threshold: PositiveFloat = 0.7
    yearly_lookback_bars: PositiveInt = 365
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 400
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaCandleSupertrendYearlyLong(Strategy):
    """MA-smoothed OHLC supertrend with yearly range filter (long default).

    FMZ index 3529 (Trend-Following-Strategy-Based-on-MA-Candles-and-Supertrend.md).
    Executable Pine: RMA MA candles, custom supertrend on smoothed OHLC, yearly
    high/low gate via ``security(..., '12M', ...)`` with ``dThreshold`` / ``rThreshold``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine default ``tradeDirection`` is
    long-only.     Rolling ``yearly_lookback_bars`` daily highs/lows approximate prior-year
    ``12M`` levels (Binance has no 12M bar spec).

    Review 2026-08-14: run supertrend exits before pending-order gate.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces 100% equity sizing). The
    preset is long-only (``allow_short`` false); if shorts were enabled, an opposite entry
    closes reduce-only first and opens only in ``on_position_closed`` once flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes when
    a completed bar breaches the percentage from the actual average entry price. Every
    exit (stop or supertrend flip) latches: cancel open orders and keep closing
    reduce-only until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    close-then-open reversal and exit latch.
    """

    def __init__(self, config: MaCandleSupertrendYearlyLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.loopback_bars)
        atr_len = int(config.atr_length)
        self._ma_open = _PineMovingAverage(config.ma_type, lb)
        self._ma_close = _PineMovingAverage(config.ma_type, lb)
        self._ma_high = _PineMovingAverage(config.ma_type, lb)
        self._ma_low = _PineMovingAverage(config.ma_type, lb)
        self._atr_ma = _PineMovingAverage(config.atr_ma_type, atr_len)
        self._yearly_highs: deque[float] = deque(maxlen=int(config.yearly_lookback_bars))
        self._yearly_lows: deque[float] = deque(maxlen=int(config.yearly_lookback_bars))
        self._prev_o_close: float | None = None
        self._prev_o_high: float | None = None
        self._prev_o_low: float | None = None
        self._long_stop_prev: float | None = None
        self._short_stop_prev: float | None = None
        self._dir = 1
        self._long_stop = 0.0
        self._short_stop = 0.0
        self._ready = False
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        signal_exit = state is not None and (
            (is_long and state["exit_long"]) or (is_short and state["exit_short"])
        )
        if self._exit_pending or stop_hit or signal_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if state is None or self._has_pending():
            return

        if (
            self.config.allow_long
            and state["long_condition"]
            and not is_long
        ):
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif (
            self.config.allow_short
            and state["short_condition"]
            and not is_short
        ):
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        vol = bar.volume.as_double()

        self._ma_open.update(open_, vol)
        self._ma_close.update(close, vol)
        self._ma_high.update(high, vol)
        self._ma_low.update(low, vol)

        if not all(
            m.initialized for m in (self._ma_open, self._ma_close, self._ma_high, self._ma_low)
        ):
            return None

        o_open = self._ma_open.value
        o_close = self._ma_close.value
        o_high = self._ma_high.value
        o_low = self._ma_low.value

        if self._prev_o_close is None:
            self._prev_o_close = o_close
            self._prev_o_high = o_high
            self._prev_o_low = o_low
            return None

        true_range = max(o_high, self._prev_o_close) - min(o_low, self._prev_o_close)
        self._atr_ma.update(true_range, vol)
        if not self._atr_ma.initialized:
            self._prev_o_close = o_close
            self._prev_o_high = o_high
            self._prev_o_low = o_low
            return None

        atr = self._atr_ma.value * float(self.config.atr_mult)
        wicks = self.config.use_wicks

        long_stop = o_close - atr
        long_stop_prev = self._long_stop_prev if self._long_stop_prev is not None else long_stop
        ref_long = self._prev_o_low if wicks else self._prev_o_close
        if ref_long > long_stop_prev:
            long_stop = max(long_stop, long_stop_prev)

        short_stop = o_close + atr
        short_stop_prev = self._short_stop_prev if self._short_stop_prev is not None else short_stop
        ref_short = self._prev_o_high if wicks else self._prev_o_close
        if ref_short < short_stop_prev:
            short_stop = min(short_stop, short_stop_prev)

        direction = self._dir
        if direction == -1 and (o_high if wicks else o_close) > short_stop_prev:
            direction = 1
        elif direction == 1 and (o_low if wicks else o_close) < long_stop_prev:
            direction = -1

        self._dir = direction
        self._long_stop = long_stop
        self._short_stop = short_stop
        self._long_stop_prev = long_stop
        self._short_stop_prev = short_stop

        self._yearly_highs.append(high)
        self._yearly_lows.append(low)
        yearly_high_ok = yearly_low_ok = False
        if len(self._yearly_highs) >= 2:
            yhigh = max(self._yearly_highs)
            ylow = min(self._yearly_lows)
            d_th = float(self.config.d_threshold)
            r_th = float(self.config.r_threshold)
            yearly_high_ok = close > yhigh * (1.0 - d_th) or close > ylow * (1.0 + r_th)
            yearly_low_ok = close < ylow * (1.0 + d_th) or close < yhigh * (1.0 - r_th)

        self._prev_o_close = o_close
        self._prev_o_high = o_high
        self._prev_o_low = o_low
        self._ready = True

        if not trade:
            return None

        long_condition = close > short_stop and direction == 1 and yearly_high_ok
        short_condition = close < long_stop and direction == -1 and yearly_low_ok
        return {
            "long_condition": long_condition,
            "short_condition": short_condition,
            "exit_long": direction == -1,
            "exit_short": direction == 1,
        }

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
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        for ma in (self._ma_open, self._ma_close, self._ma_high, self._ma_low, self._atr_ma):
            ma.reset()
        self._yearly_highs.clear()
        self._yearly_lows.clear()
        self._prev_o_close = None
        self._prev_o_high = None
        self._prev_o_low = None
        self._long_stop_prev = None
        self._short_stop_prev = None
        self._dir = 1
        self._ready = False
        self._exit_pending = False
        self._deferred_entry = None

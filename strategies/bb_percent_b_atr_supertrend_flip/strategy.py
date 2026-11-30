from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    HullMovingAverage,
    SimpleMovingAverage,
    WeightedMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Rma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._count = 0
        self._sum = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, src: float) -> None:
        self._count += 1
        if self._count < self._length:
            self._sum += src
            return
        if self._count == self._length:
            self._sum += src
            self.value = self._sum / self._length
            self.initialized = True
            return
        self.value = (self.value * (self._length - 1) + src) / self._length

    def reset(self) -> None:
        self._count = 0
        self._sum = 0.0
        self.value = 0.0
        self.initialized = False


class _Vwma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._pv: deque[float] = deque(maxlen=length)
        self._vol: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.initialized = False

    def update(self, price: float, volume: float) -> None:
        self._pv.append(price * volume)
        self._vol.append(volume)
        if len(self._vol) < self._length:
            return
        denom = sum(self._vol)
        self.value = sum(self._pv) / denom if denom else 0.0
        self.initialized = True

    def reset(self) -> None:
        self._pv.clear()
        self._vol.clear()
        self.value = 0.0
        self.initialized = False


class _TypedMA:
    def __init__(self, length: int, ma_type: str) -> None:
        self._ma_type = ma_type.lower()
        if self._ma_type == "ema":
            self._ind: object = ExponentialMovingAverage(length)
        elif self._ma_type == "hma":
            self._ind = HullMovingAverage(length)
        elif self._ma_type == "wma":
            self._ind = WeightedMovingAverage(length)
        elif self._ma_type == "rma":
            self._ind = _Rma(length)
        elif self._ma_type == "vwma":
            self._ind = _Vwma(length)
        else:
            self._ind = SimpleMovingAverage(length)

    def update(self, src: float, volume: float = 0.0) -> None:
        if self._ma_type == "vwma":
            self._ind.update(src, volume)  # type: ignore[union-attr]
        else:
            self._ind.update_raw(src)  # type: ignore[union-attr]

    @property
    def initialized(self) -> bool:
        return bool(self._ind.initialized)

    @property
    def value(self) -> float:
        return float(self._ind.value)

    def reset(self) -> None:
        reset = getattr(self._ind, "reset", None)
        if callable(reset):
            reset()


def _percent_b(src: float, hist: deque[float], length: int, stdev_mult: float) -> float | None:
    hist.append(src)
    if len(hist) < length:
        return None
    window = list(hist)[-length:]
    middle = sum(window) / length
    stdev = sqrt(sum((x - middle) ** 2 for x in window) / length)
    width = 2.0 * stdev_mult * stdev
    if width == 0.0:
        return 50.0
    return (src - (middle - stdev_mult * stdev)) * 100.0 / width


class BbPercentBAtrSupertrendFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 100
    bb_stdev: PositiveFloat = 10.0
    use_moving_average: bool = True
    ma_type: str = "rma"
    lookback_period: PositiveInt = 22
    atr_ma_type: str = "hma"
    atr_length: PositiveInt = 10
    atr_mult: PositiveFloat = 4.0
    wicks: bool = False
    consider_yearly_high_low: bool = False
    consider_new_long_term_high_lows: bool = False
    short_high_low_period: PositiveInt = 100
    long_high_low_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 60
    warmup_days: PositiveInt = 150


class BbPercentBAtrSupertrendFlip(Strategy):
    """SuperTrend flip on smoothed Bollinger percent-B candles.

    FMZ index 4482 (Bollinger-Percentage-Bands-Trading-Strategy.md). Builds %B
    OHLC from BB(100, 10) on each price field, optionally RMA-smooths (default
    on, length 22), then an HMA ATR SuperTrend on those %B candles. Long while
    ``dir==1``; short while ``dir==-1``. A bounded completed-close percent stop
    and maximum holding time provide reduce-only safety exits. Yearly and
    100/200 high-low filters default off per Pine. Optional ``security(12M)``
    yearly path is approximated with 365-bar extremes only when the flag is on.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbPercentBAtrSupertrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._open_hist: deque[float] = deque(maxlen=bb_len + 5)
        self._high_hist: deque[float] = deque(maxlen=bb_len + 5)
        self._low_hist: deque[float] = deque(maxlen=bb_len + 5)
        self._close_hist: deque[float] = deque(maxlen=bb_len + 5)
        look = int(config.lookback_period)
        self._ma_open = _TypedMA(look, str(config.ma_type))
        self._ma_high = _TypedMA(look, str(config.ma_type))
        self._ma_low = _TypedMA(look, str(config.ma_type))
        self._ma_close = _TypedMA(look, str(config.ma_type))
        self._atr_ma = _TypedMA(int(config.atr_length), str(config.atr_ma_type))
        hl_len = max(int(config.long_high_low_period), 365)
        self._price_highs: deque[float] = deque(maxlen=hl_len)
        self._price_lows: deque[float] = deque(maxlen=hl_len)
        self._dir = 1
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._prev_pct_close: float | None = None
        self._prev_pct_high: float | None = None
        self._prev_pct_low: float | None = None
        self._bars_in_position = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._bars_in_position += 1
            if self._risk_exit_hit(
                close,
                entry_price=self._average_entry_price(),
                is_long=is_long,
                is_short=is_short,
            ):
                if self._flatten_if_no_pending():
                    self._reset_trade()
                return
        elif self._bars_in_position > 0 and not self._has_pending():
            self._reset_trade()

        if is_long and signals["exit_buy"]:
            if self._flatten_if_no_pending():
                self._reset_trade()
            is_long = False
        if is_short and signals["exit_sell"]:
            if self._flatten_if_no_pending():
                self._reset_trade()
            is_short = False

        if self._has_pending():
            return

        if signals["buy"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signals["sell"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _yearly_conditions(self, close: float) -> tuple[bool, bool]:
        if not self.config.consider_yearly_high_low:
            return True, True
        highs = list(self._price_highs)
        lows = list(self._price_lows)
        if len(highs) < 365:
            return True, True
        yhigh = max(highs[-365:])
        ylow = min(lows[-365:])
        yhigh_last = max(highs[-730:-365]) if len(highs) >= 730 else None
        ylow_last = min(lows[-730:-365]) if len(lows) >= 730 else None
        yhigh_llast = max(highs[-1095:-730]) if len(highs) >= 1095 else None
        ylow_llast = min(lows[-1095:-730]) if len(lows) >= 1095 else None
        if yhigh_last is None:
            yearly_trend_up = close > yhigh
        elif yhigh_llast is None:
            yearly_trend_up = close > max(yhigh, yhigh_last)
        else:
            yearly_trend_up = close > max(yhigh, min(yhigh_last, yhigh_llast))
        yearly_high = ((yhigh_last is None or yhigh > yhigh_last) and (
            yhigh_llast is None or yhigh > yhigh_llast
        )) or yearly_trend_up
        if ylow_last is None:
            yearly_trend_down = close < ylow
        elif ylow_llast is None:
            yearly_trend_down = close < min(ylow, ylow_last)
        else:
            yearly_trend_down = close < min(ylow, max(ylow_last, ylow_llast))
        yearly_low = ((ylow_last is None or ylow < ylow_last) and (
            ylow_llast is None or ylow < ylow_llast
        )) or yearly_trend_down
        return yearly_high, yearly_low

    def _new_high_low(self) -> tuple[bool, bool]:
        if not self.config.consider_new_long_term_high_lows:
            return True, True
        short_n = int(self.config.short_high_low_period)
        long_n = int(self.config.long_high_low_period)
        if len(self._price_highs) < long_n:
            return True, True
        highs = list(self._price_highs)
        lows = list(self._price_lows)
        new_high = max(highs[-short_n:]) == max(highs[-long_n:])
        new_low = min(lows[-short_n:]) == min(lows[-long_n:])
        return new_high, new_low

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._price_highs.append(high)
        self._price_lows.append(low)

        length = int(self.config.bb_length)
        stdev_mult = float(self.config.bb_stdev)
        pb_open = _percent_b(open_, self._open_hist, length, stdev_mult)
        pb_high = _percent_b(high, self._high_hist, length, stdev_mult)
        pb_low = _percent_b(low, self._low_hist, length, stdev_mult)
        pb_close = _percent_b(close, self._close_hist, length, stdev_mult)
        if pb_open is None or pb_high is None or pb_low is None or pb_close is None:
            return None

        self._ma_open.update(pb_open, volume)
        self._ma_high.update(pb_high, volume)
        self._ma_low.update(pb_low, volume)
        self._ma_close.update(pb_close, volume)
        if self.config.use_moving_average:
            if not all(
                ma.initialized
                for ma in (self._ma_open, self._ma_high, self._ma_low, self._ma_close)
            ):
                return None
            new_open = self._ma_open.value
            new_high = self._ma_high.value
            new_low = self._ma_low.value
            new_close = self._ma_close.value
        else:
            new_open = pb_open
            new_high = pb_high
            new_low = pb_low
            new_close = pb_close
        _ = new_open

        prev_close = self._prev_pct_close
        if prev_close is None:
            self._prev_pct_close = new_close
            self._prev_pct_high = new_high
            self._prev_pct_low = new_low
            return None

        true_range = max(new_high, prev_close) - min(new_low, prev_close)
        self._atr_ma.update(true_range, volume)
        if not self._atr_ma.initialized:
            self._prev_pct_close = new_close
            self._prev_pct_high = new_high
            self._prev_pct_low = new_low
            return None

        atr = self._atr_ma.value * float(self.config.atr_mult)
        long_stop = new_close - atr
        short_stop = new_close + atr
        long_stop_prev = self._long_stop if self._long_stop is not None else long_stop
        short_stop_prev = self._short_stop if self._short_stop is not None else short_stop
        wicks = bool(self.config.wicks)
        prev_low = self._prev_pct_low if self._prev_pct_low is not None else new_low
        prev_high = self._prev_pct_high if self._prev_pct_high is not None else new_high
        ref_long = prev_low if wicks else prev_close
        ref_short = prev_high if wicks else prev_close
        if ref_long > long_stop_prev:
            long_stop = max(long_stop, long_stop_prev)
        if ref_short < short_stop_prev:
            short_stop = min(short_stop, short_stop_prev)

        probe_up = new_high if wicks else new_close
        probe_down = new_low if wicks else new_close
        new_dir = self._dir
        if self._dir == -1 and probe_up > short_stop_prev:
            new_dir = 1
        elif self._dir == 1 and probe_down < long_stop_prev:
            new_dir = -1

        self._dir = new_dir
        self._long_stop = long_stop
        self._short_stop = short_stop
        self._prev_pct_close = new_close
        self._prev_pct_high = new_high
        self._prev_pct_low = new_low

        yearly_high, yearly_low = self._yearly_conditions(close)
        new_high_ok, new_low_ok = self._new_high_low()
        buy = new_dir == 1 and yearly_high and new_high_ok
        exit_buy = new_dir == -1
        sell = new_dir == -1 and yearly_low and new_low_ok
        exit_sell = new_dir == 1
        if not trade:
            return None
        return {
            "buy": buy,
            "exit_buy": exit_buy,
            "sell": sell,
            "exit_sell": exit_sell,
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
            self._bars_in_position = 0

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _risk_exit_hit(
        self,
        close: float,
        *,
        entry_price: float | None,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        stop_hit = entry_price is not None and (
            (is_long and close <= entry_price * (1.0 - stop_fraction))
            or (is_short and close >= entry_price * (1.0 + stop_fraction))
        )
        return stop_hit or self._bars_in_position >= int(self.config.max_hold_bars)

    def _reset_trade(self) -> None:
        self._bars_in_position = 0

    def _flatten_if_no_pending(self) -> bool:
        if self._has_pending():
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def _qty(self, price: float):
        # Opening orders use current equity plus filled and reserved exposure; exits use the actual position.
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-percent-b-atr-supertrend-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-percent-b-atr-supertrend-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._open_hist.clear()
        self._high_hist.clear()
        self._low_hist.clear()
        self._close_hist.clear()
        self._ma_open.reset()
        self._ma_high.reset()
        self._ma_low.reset()
        self._ma_close.reset()
        self._atr_ma.reset()
        self._price_highs.clear()
        self._price_lows.clear()
        self._dir = 1
        self._long_stop = None
        self._short_stop = None
        self._prev_pct_close = None
        self._prev_pct_high = None
        self._prev_pct_low = None
        self._reset_trade()

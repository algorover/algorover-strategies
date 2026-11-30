from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "wavetrend-ema-rsimfi-atr-bracket-flip"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def crossed(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return (prev_a <= prev_b and a > b) or (prev_a >= prev_b and a < b)


class _WilderRma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _PineAtr:
    def __init__(self, period: int) -> None:
        self._rma = _WilderRma(period)
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        return self._rma.update(tr)

    @property
    def value(self) -> float | None:
        return self._rma.value


class WavetrendEmaRsimfiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 12
    average_length: PositiveInt = 12
    wt_overbought: float = 53.0
    wt_oversold: float = -53.0
    rsimfi_period: PositiveInt = 80
    rsimfi_multiplier: PositiveFloat = 200.0
    rsimfi_offset: PositiveFloat = 2.0
    ema_trend_length: PositiveInt = 200
    ema_pullback_length: PositiveInt = 50
    enable_long: bool = True
    enable_short: bool = True
    enable_atr_exit: bool = True
    atr_length: PositiveInt = 11
    atr_profit_factor_long: PositiveFloat = 6.0
    atr_stop_factor_long: PositiveFloat = 5.0
    atr_profit_factor_short: PositiveFloat = 3.0
    atr_stop_factor_short: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class WavetrendEmaRsimfiAtrBracketFlip(Strategy):
    """WaveTrend cross with RSI-MFI and dual EMA pullback plus ATR brackets.

    FMZ index 4648 (指标组合突破趋势追踪策略Strategy-of-Indicators-Combination-Breakthrough-
    Trend-Tracking.md). Long when price is above 200 EMA, WaveTrend buy signal in oversold
    zone, RSI-MFI positive, and 50 EMA pullback breakout with prior three-bar confirmation;
    short mirrors. ATR stop/limit brackets at entry. Source ``period: 1d`` with ``EMA
    Timeframe`` 30 → ``30-MINUTE-LAST-EXTERNAL``. Review 2026-08-19: ATR uses Pine
    Wilder RMA; long/short require non-zero ``wt1`` per Pine ``wavetrendlong`` /
    ``wavetrendshort``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    ATR stop is the loss exit, so ``enable_atr_exit`` must stay true. Brackets are recorded
    when the entry is sized and submitted; a stop/limit hit cancels orders and latches
    reduce-only closes until flat with nothing pending. After a restart an open position
    without a bracket record gets it rebuilt from the actual average entry and the current
    ATR (or is closed if ATR is not ready); a net position without a strategy position
    record is closed. Entries still require a flat account.
    """

    def __init__(self, config: WavetrendEmaRsimfiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not config.enable_atr_exit:
            raise ValueError("enable_atr_exit must be true: the ATR stop is the loss exit")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_trend = ExponentialMovingAverage(int(config.ema_trend_length))
        self._ema_pullback = ExponentialMovingAverage(int(config.ema_pullback_length))
        self._rsimfi_sma = SimpleMovingAverage(int(config.rsimfi_period))
        self._esa: float | None = None
        self._d: float | None = None
        self._wt1: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=4)
        self._prev_wt1: float | None = None
        self._prev_wt2: float | None = None
        self._close_history: deque[float] = deque(maxlen=12)
        self._ema2_history: deque[float] = deque(maxlen=12)
        self._atr = _PineAtr(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._range_start = datetime(2020, 1, 1, tzinfo=timezone.utc)
        self._range_end = datetime(9999, 1, 1, 23, 59, tzinfo=timezone.utc)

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_exit(high=high, low=low, long=is_long)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        if not self._in_window(bar):
            return
        if is_long or is_short:
            return
        close = bar.close.as_double()
        atr_val = self._current_atr()
        if signals["long"] and self.config.enable_long and atr_val is not None:
            self._enter(OrderSide.BUY, close, atr_val)
        elif signals["short"] and self.config.enable_short and atr_val is not None:
            self._enter(OrderSide.SELL, close, atr_val)

    def _bracket_exit(self, *, high: float, low: float, long: bool) -> bool:
        """Stop/limit check; rebuilds a missing bracket from the actual average entry."""
        side = 1 if long else -1
        if self._bracket_side != side:
            entry = self._avg_entry()
            atr_val = self._current_atr()
            if entry is None or atr_val is None:
                # No strategy position record or no ATR yet: exit rather than hold unprotected.
                return True
            self._set_brackets(entry=entry, atr_val=atr_val, long=long)
            self._bracket_side = side
        return self._bracket_hit(high=high, low=low, long=long)

    def _in_window(self, bar: Bar) -> bool:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return self._range_start <= ts <= self._range_end

    def _current_atr(self) -> float | None:
        return self._atr.value

    def _set_brackets(self, *, entry: float, atr_val: float, long: bool) -> None:
        if not self.config.enable_atr_exit:
            self._stop_price = 0.0
            self._take_profit_price = 0.0
            return
        if long:
            self._stop_price = entry - atr_val * float(self.config.atr_stop_factor_long)
            self._take_profit_price = entry + atr_val * float(self.config.atr_profit_factor_long)
        else:
            self._stop_price = entry + atr_val * float(self.config.atr_stop_factor_short)
            self._take_profit_price = entry - atr_val * float(self.config.atr_profit_factor_short)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if not self.config.enable_atr_exit or self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _wt2(self) -> float | None:
        if len(self._wt1_history) < 4:
            return None
        return sum(self._wt1_history) / 4.0

    def _three_above(self, start: int) -> bool:
        closes = list(self._close_history)
        emas = list(self._ema2_history)
        end = start + 3
        if len(closes) < end + 1 or len(emas) < end + 1:
            return False
        return all(closes[-off] > emas[-off] for off in range(start + 1, start + 4))

    def _three_below(self, start: int) -> bool:
        closes = list(self._close_history)
        emas = list(self._ema2_history)
        end = start + 3
        if len(closes) < end + 1 or len(emas) < end + 1:
            return False
        return all(closes[-off] < emas[-off] for off in range(start + 1, start + 4))

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        span = max(h - l, 1e-12)
        body = ((c - o) / span) * float(self.config.rsimfi_multiplier)
        self._rsimfi_sma.update_raw(body)
        self._ema_trend.update_raw(c)
        self._ema_pullback.update_raw(c)
        self._close_history.append(c)
        if self._ema_pullback.initialized:
            self._ema2_history.append(float(self._ema_pullback.value))

        self._atr.update(h, l, c)

        ap = (h + l + c) / 3.0
        chlen = int(self.config.channel_length)
        avg = int(self.config.average_length)
        self._esa = ema_next(self._esa, ap, chlen)
        self._d = ema_next(self._d, abs(ap - self._esa), chlen)
        if self._esa is None or self._d is None:
            return None
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        prev_wt1 = self._wt1
        self._wt1 = ema_next(self._wt1, ci, avg)
        if self._wt1 is None:
            return None
        self._wt1_history.append(self._wt1)
        wt2 = self._wt2()
        if wt2 is None or not self._ema_trend.initialized or not self._ema_pullback.initialized:
            self._prev_wt1 = self._wt1
            self._prev_wt2 = wt2
            return None
        if not self._rsimfi_sma.initialized:
            self._prev_wt1 = self._wt1
            self._prev_wt2 = wt2
            return None

        prev_wt2 = self._prev_wt2
        wt_cross = (
            prev_wt1 is not None
            and prev_wt2 is not None
            and crossed(prev_wt1, prev_wt2, self._wt1, wt2)
        )
        wt_os = wt2 <= float(self.config.wt_oversold)
        wt_ob = wt2 >= float(self.config.wt_overbought)
        wt_up = wt2 - self._wt1 <= 0.0
        wt_down = wt2 - self._wt1 >= 0.0
        buy_signal = wt_cross and wt_os and wt_up
        sell_signal = wt_cross and wt_ob and wt_down
        rsimfi = float(self._rsi_mfi_value()) - float(self.config.rsimfi_offset)
        ema1 = float(self._ema_trend.value)
        ema2 = float(self._ema_pullback.value)
        closes = list(self._close_history)
        prev_close = closes[-2] if len(closes) >= 2 else c
        prev_ema2 = list(self._ema2_history)[-2] if len(self._ema2_history) >= 2 else ema2

        emapblong1 = c > ema2 and prev_close < prev_ema2
        emapbshort1 = c < ema2 and prev_close > prev_ema2
        emapblong2 = (
            self._three_above(2) or self._three_above(5) or self._three_above(8)
        )
        emapbshort2 = (
            self._three_below(2) or self._three_below(5) or self._three_below(8)
        )
        wt1_active = self._wt1 != 0.0
        long_condition = (
            c > ema1
            and wt1_active
            and wt2 < 0.0
            and buy_signal
            and rsimfi > 0.0
            and emapblong1
            and emapblong2
        )
        short_condition = (
            c < ema1
            and wt1_active
            and wt2 > 0.0
            and sell_signal
            and rsimfi < 0.0
            and emapbshort1
            and emapbshort2
        )
        self._prev_wt1 = self._wt1
        self._prev_wt2 = wt2
        if not trade:
            return {"long": long_condition, "short": short_condition}
        return {"long": long_condition, "short": short_condition}

    def _rsi_mfi_value(self) -> float:
        return float(self._rsimfi_sma.value)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr_val: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        long = side == OrderSide.BUY
        self._set_brackets(entry=price, atr_val=atr_val, long=long)
        self._bracket_side = 1 if long else -1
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._clear_brackets()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageFactory
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-filter-pullback-long"


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return self.value
        self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.hist: float | None = None
        self._prev_hist: float | None = None

    def update(self, close: float) -> tuple[float | None, float | None]:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return None, None
        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            return None, None
        prev_hist = self.hist
        self.hist = macd - float(self._signal.value)
        self._prev_hist = prev_hist
        return self.hist, prev_hist

    @property
    def initialized(self) -> bool:
        return self.hist is not None

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.hist = None
        self._prev_hist = None


class _SuperTrend:
    def __init__(self, period: int, multiplier: float, *, use_wilder_atr: bool) -> None:
        self._atr = AverageTrueRange(period, MovingAverageType.WILDER) if use_wilder_atr else None
        self._tr_sma = _Rma(period) if not use_wilder_atr else None
        self._multiplier = multiplier
        self._use_wilder_atr = use_wilder_atr
        self._prev_close: float | None = None
        self._up: float | None = None
        self._down: float | None = None
        self.trend = 1
        self._prev_trend = 1

    def update(self, high: float, low: float, close: float) -> bool | None:
        prev_close = self._prev_close
        if self._use_wilder_atr:
            assert self._atr is not None
            self._atr.update_raw(high, low, close)
            atr = float(self._atr.value) if self._atr.initialized else None
        else:
            tr = high - low
            if prev_close is not None:
                tr = max(tr, abs(high - prev_close), abs(low - prev_close))
            assert self._tr_sma is not None
            atr = self._tr_sma.update(tr)
        self._prev_close = close
        if atr is None:
            return None
        src = close
        raw_up = src - self._multiplier * atr
        raw_down = src + self._multiplier * atr
        up1 = raw_up if self._up is None else self._up
        down1 = raw_down if self._down is None else self._down
        prior_close = close if prev_close is None else prev_close
        self._up = max(raw_up, up1) if prior_close > up1 else raw_up
        self._down = min(raw_down, down1) if prior_close < down1 else raw_down
        self._prev_trend = self.trend
        if self.trend == -1 and close > down1:
            self.trend = 1
        elif self.trend == 1 and close < up1:
            self.trend = -1
        return self.trend == 1 and self._prev_trend == -1

    def reset(self) -> None:
        if self._atr is not None:
            self._atr.reset()
        if self._tr_sma is not None:
            self._tr_sma.reset()
        self._prev_close = None
        self._up = None
        self._down = None
        self.trend = 1
        self._prev_trend = 1


class SupertrendFilterPullbackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 21
    ema_mid_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    stoch_rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_k: PositiveInt = 3
    stoch_d: PositiveInt = 3
    look_for_bars: PositiveInt = 5
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 3.0
    use_ema_filter: bool = True
    use_rsi_filter: bool = True
    use_macd_filter: bool = True
    use_wilder_atr: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class SupertrendFilterPullbackLong(Strategy):
    """EMA/MACD/RSI/stoch filtered SuperTrend pullback long with ATR bracket.

    FMZ index 5380 (Mini-Pullback-Supertrend-Strategy.md). Long when SuperTrend flips
    up with optional EMA stack, MACD histogram filter, RSI>=50, and recent stoch cross
    from oversold. Bracket stop/limit at entry from 1.5x/3x ATR. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: SupertrendFilterPullbackLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._ema1 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema2 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema3 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._stoch_rsi = RelativeStrengthIndex(int(config.stoch_rsi_length), ma_type=MovingAverageType.WILDER)
        self._stoch_k = MovingAverageFactory.create(3, MovingAverageType.SIMPLE)
        self._stoch_d = MovingAverageFactory.create(3, MovingAverageType.SIMPLE)
        self._stoch_window: deque[float] = deque(maxlen=int(config.stoch_length))
        self._k_history: deque[float] = deque(maxlen=int(config.look_for_bars) + 2)
        self._d_history: deque[float] = deque(maxlen=int(config.look_for_bars) + 2)
        self._supertrend = _SuperTrend(int(config.atr_period), float(config.atr_multiplier), use_wilder_atr=config.use_wilder_atr)
        self._entry_atr = AverageTrueRange(int(config.atr_period), MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit = 0.0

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        buy_sig = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)

        stop_hit = tp_hit = False
        if in_position:
            stop_hit, tp_hit = self._bracket_legs(is_long, high, low)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        entry = None
        if buy_sig and (tp_hit or not is_long):
            atr = float(self._entry_atr.value) if self._entry_atr.initialized else 0.0
            entry = (
                close,
                close - float(self.config.stop_atr_mult) * atr,
                close + float(self.config.take_profit_atr_mult) * atr,
            )
        if tp_hit:
            # Close first; a same-bar entry opens only once actually flat with nothing pending.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def _bracket_legs(self, is_long: bool, high: float, low: float) -> tuple[bool, bool]:
        """Return (stop_hit, take_profit_hit); missing bracket state (restart) exits via the stop path."""
        if not is_long or self._stop_price <= 0.0:
            return True, False
        return low <= self._stop_price, high >= self._take_profit

    def _stoch_cross_recent(self) -> tuple[float, float, bool]:
        look = int(self.config.look_for_bars)
        hits = 0
        ks = list(self._k_history)
        ds = list(self._d_history)
        for i in range(min(look + 1, len(ks) - 1)):
            k_now = ks[-(i + 1)]
            d_now = ds[-(i + 1)]
            k_prev = ks[-(i + 2)]
            d_prev = ds[-(i + 2)]
            if k_now > d_now and k_prev < d_prev and k_prev < 20.0 and d_prev < 20.0:
                hits += 1
        k = ks[-1] if ks else 0.0
        d = ds[-1] if ds else 0.0
        stoch_ok = hits > 0 and not (k > 80.0 and d > 80.0)
        return k, d, stoch_ok

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        self._ema3.update_raw(close)
        hist, prev_hist = self._macd.update(close)
        self._rsi.update_raw(close)
        self._entry_atr.update_raw(high, low, close)
        rsi_stoch = float(self._stoch_rsi.value) * 100.0 if self._stoch_rsi.initialized else None
        if rsi_stoch is not None:
            self._stoch_window.append(rsi_stoch)
            if len(self._stoch_window) == self._stoch_window.maxlen:
                window = list(self._stoch_window)
                lowest = min(window)
                highest = max(window)
                raw_k = 0.0 if highest == lowest else 100.0 * (rsi_stoch - lowest) / (highest - lowest)
                self._stoch_k.update_raw(raw_k)
                if self._stoch_k.initialized:
                    k_val = float(self._stoch_k.value)
                    self._stoch_d.update_raw(k_val)
                    if self._stoch_d.initialized:
                        self._k_history.append(k_val)
                        self._d_history.append(float(self._stoch_d.value))
        buy_flip = self._supertrend.update(high, low, close)
        if buy_flip is None:
            return False
        if not trade:
            return False
        if not all(x.initialized for x in (self._ema1, self._ema2, self._ema3, self._rsi)):
            return False
        if hist is None or prev_hist is None:
            return False
        rsi_val = float(self._rsi.value) * 100.0
        ema_ok = (
            float(self._ema1.value) > float(self._ema2.value) > float(self._ema3.value)
            if self.config.use_ema_filter
            else True
        )
        rsi_ok = rsi_val >= 50.0 if self.config.use_rsi_filter else True
        macd_ok = (hist >= 0.0 or hist < prev_hist) if self.config.use_macd_filter else True
        _, _, stoch_ok = self._stoch_cross_recent()
        return bool(buy_flip and ema_ok and rsi_ok and macd_ok and stoch_ok)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float, stop_price: float, take_profit: float) -> None:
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
        self._stop_price = stop_price
        self._take_profit = take_profit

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
        self._enter(*entry)

    def _on_flat(self) -> None:
        self._stop_price = 0.0
        self._take_profit = 0.0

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema1.reset()
        self._ema2.reset()
        self._ema3.reset()
        self._macd.reset()
        self._rsi.reset()
        self._stoch_rsi.reset()
        self._stoch_k.reset()
        self._stoch_d.reset()
        self._stoch_window.clear()
        self._k_history.clear()
        self._d_history.clear()
        self._supertrend.reset()
        self._entry_atr.reset()
        self._stop_price = 0.0
        self._take_profit = 0.0

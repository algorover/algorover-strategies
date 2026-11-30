from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Psar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            return
        if self._bar_index == 1:
            if close > close:
                pass
            low_prev = low
            high_prev = high
            close_cur = close
            close_prev = close
            if close_cur > close_prev:
                self.uptrend = True
                self.ep = high
                prev_sar = low_prev
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = high_prev
                prev_ep = low
            self.sar = prev_sar + self.start * (prev_ep - prev_sar)
            self._initialized = True
            self.next_bar_sar = self.sar
            return

        self.sar = self.next_bar_sar
        first_trend_bar = False
        if self.uptrend:
            if self.sar > low:
                first_trend_bar = True
                self.uptrend = False
                self.sar = max(self.ep, high)
                self.ep = low
                self.af = self.start
        else:
            if self.sar < high:
                first_trend_bar = True
                self.uptrend = True
                self.sar = min(self.ep, low)
                self.ep = high
                self.af = self.start
        if not first_trend_bar:
            if self.uptrend:
                if high > self.ep:
                    self.ep = high
                    self.af = min(self.af + self.increment, self.maximum)
            elif low < self.ep:
                self.ep = low
                self.af = min(self.af + self.increment, self.maximum)
        self.next_bar_sar = self.sar + self.af * (self.ep - self.sar)

    def update_bar(
        self,
        high: float,
        low: float,
        close: float,
        prev_high: float,
        prev_low: float,
        prev_close: float,
        prev_prev_high: float | None = None,
        prev_prev_low: float | None = None,
    ) -> None:
        """Advance PSAR using explicit prior bar values (Pine bar_index semantics)."""
        self._bar_index += 1
        if self._bar_index == 0:
            return
        if self._bar_index == 1:
            if close > prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = prev_high
                prev_ep = low
            self.sar = prev_sar + self.start * (prev_ep - prev_sar)
            self._initialized = True
        else:
            self.sar = self.next_bar_sar
            first_trend_bar = False
            if self.uptrend:
                if self.sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    self.sar = max(self.ep, high)
                    self.ep = low
                    self.af = self.start
            else:
                if self.sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    self.sar = min(self.ep, low)
                    self.ep = high
                    self.af = self.start
            if not first_trend_bar:
                if self.uptrend:
                    if high > self.ep:
                        self.ep = high
                        self.af = min(self.af + self.increment, self.maximum)
                elif low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self.increment, self.maximum)
            if self.uptrend:
                self.sar = min(self.sar, prev_low)
                if prev_prev_low is not None:
                    self.sar = min(self.sar, prev_prev_low)
            else:
                self.sar = max(self.sar, prev_high)
                if prev_prev_high is not None:
                    self.sar = max(self.sar, prev_prev_high)
        self.next_bar_sar = self.sar + self.af * (self.ep - self.sar)

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = self.start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._initialized = False


class CryptoHiloPsarMacdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 9
    macd_slow: PositiveInt = 20
    macd_signal: PositiveInt = 7
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    cci_length: PositiveInt = 15
    atr_length: PositiveInt = 4
    atr_multiplier: PositiveFloat = 1.0
    sma_fast: PositiveInt = 4
    sma_slow: PositiveInt = 26
    take_profit_pct: PositiveFloat = 15.0
    stop_loss_pct: PositiveFloat = 0.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 60


class CryptoHiloPsarMacdBracket(Strategy):
    """High/low swing entries with PSAR, MACD, CCI buffer, and SMA diff filters.

    FMZ index 3296 (High-Low-Cryptocurrency-Strategy-Based-on-Multiple-Indicators.md).
    Executable Pine long/short on swing highs/lows plus MACD histogram, PSAR trend,
    CCI-ATR buffer color, and percent SMA diff sign. Brackets via Pine tp/sl inputs
    (0.15 / 0.005 of close → 15% / 0.5% of entry).     Source ``period: 45m`` unsupported
    on Binance → ``1-HOUR-LAST-EXTERNAL``; bar-count lengths scaled ×45/60.
    Managed capital-fraction sizing replaces Pine sizing.

    Changelog:
    - 2026-08-14: MACD signal uses EMA (Pine ``sma_signal=false``); CCI uses
      ``cci(close, n)`` mean-deviation; PSAR clamps to ``low[1]/low[2]`` and
      ``high[1]/high[2]``.
    """

    def __init__(self, config: CryptoHiloPsarMacdBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds the exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.macd_fast))
        self._slow = SimpleMovingAverage(int(config.macd_slow))
        self._signal = ExponentialMovingAverage(int(config.macd_signal))
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow))
        self._psar = _Psar(config.psar_start, config.psar_increment, config.psar_maximum)
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._closes: deque[float] = deque(maxlen=5)
        self._tr_hist: deque[float] = deque(maxlen=int(config.atr_length) + 2)
        self._cci_prev: float | None = None
        self._buffer_up = 0.0
        self._buffer_dn = 0.0
        self._x = 0.0
        self._swap = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_prev_high: float | None = None
        self._prev_prev_low: float | None = None
        self._exit_pending = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        signals = self._advance(bar, trade=True)
        if is_long or is_short:
            if self._exit_pending or self._bracket_hit(long=is_long, high=high, low=low):
                self._exit_pending = True
                if not self._has_pending():
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        elif not self._has_pending():
            self._clear_brackets()
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if (long_sig and is_short) or (short_sig and is_long):
            # Keep the old protection until the old position is actually flat.
            self._exit_pending = True
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._enter(OrderSide.SELL, close)

    def _roll_bar_history(self, high: float, low: float, close: float) -> None:
        self._prev_prev_high = self._prev_high
        self._prev_prev_low = self._prev_low
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close

        if prev_high is not None and prev_low is not None and prev_close is not None:
            self._psar.update_bar(
                high,
                low,
                close,
                prev_high,
                prev_low,
                prev_close,
                self._prev_prev_high,
                self._prev_prev_low,
            )

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            self._roll_bar_history(high, low, close)
            return None
        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if not self._signal.initialized or not self._psar.initialized:
            self._roll_bar_history(high, low, close)
            return None
        hist = macd - float(self._signal.value)

        tr = high - low
        if prev_high is not None and prev_low is not None and prev_close is not None:
            tr = max(tr, abs(high - prev_close), abs(low - prev_close))
        self._tr_hist.append(tr)
        atr_len = int(self.config.atr_length)
        if len(self._tr_hist) < atr_len:
            self._roll_bar_history(high, low, close)
            return None
        atr_sma = sum(list(self._tr_hist)[-atr_len:]) / atr_len
        cci_len = int(self.config.cci_length)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < cci_len:
            self._roll_bar_history(high, low, close)
            return None
        close_window = list(self._closes)[-cci_len:]
        sma_close = sum(close_window) / cci_len
        mean_dev = sum(abs(c - sma_close) for c in close_window) / cci_len
        this_cci = 0.0 if mean_dev == 0.0 else (close - sma_close) / (0.015 * mean_dev)
        last_cci = self._cci_prev if self._cci_prev is not None else this_cci
        buffer_dn = high + float(self.config.atr_multiplier) * atr_sma
        buffer_up = low - float(self.config.atr_multiplier) * atr_sma
        if this_cci >= 0.0 and last_cci < 0.0:
            buffer_up = self._buffer_dn
        if this_cci <= 0.0 and last_cci > 0.0:
            buffer_dn = self._buffer_up
        if this_cci >= 0.0:
            if buffer_up < self._buffer_up:
                buffer_up = self._buffer_up
        elif this_cci <= 0.0:
            if buffer_dn > self._buffer_dn:
                buffer_dn = self._buffer_dn
        if this_cci >= 0.0:
            x = buffer_up
        elif this_cci <= 0.0:
            x = buffer_dn
        else:
            x = self._x
        if x > self._x:
            swap = 1.0
        elif x < self._x:
            swap = -1.0
        else:
            swap = self._swap
        swap4_bull = this_cci >= 0.0
        self._buffer_up = buffer_up
        self._buffer_dn = buffer_dn
        self._x = x
        self._swap = swap
        self._cci_prev = this_cci

        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        if not self._sma_fast.initialized or not self._sma_slow.initialized:
            self._roll_bar_history(high, low, close)
            return None
        smadif = (float(self._sma_fast.value) - float(self._sma_slow.value)) / close * 100.0

        long_sig = short_sig = False
        if len(self._highs) >= 4 and len(self._lows) >= 4 and len(self._closes) >= 3:
            h = list(self._highs)
            lo = list(self._lows)
            cl = list(self._closes)
            long_sig = (
                h[-1] > h[-2]
                and h[-2] > h[-3]
                and cl[-3] > h[-4]
                and hist > 0.0
                and self._psar.uptrend
                and smadif < 0.0
                and swap4_bull
            )
            short_sig = (
                lo[-1] < lo[-2]
                and lo[-2] < lo[-3]
                and cl[-3] < lo[-4]
                and hist < 0.0
                and not self._psar.uptrend
                and smadif > 0.0
                and not swap4_bull
            )

        self._roll_bar_history(high, low, close)
        if not trade:
            return (False, False)
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._exit_pending = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._has_pending() or self._exit_pending:
            return
        qty = self._qty(price)
        if qty is None:
            return
        self._set_brackets(entry=price, long=side == OrderSide.BUY)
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
                strategy_slug="crypto-hilo-psar-macd-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="crypto-hilo-psar-macd-bracket", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._psar.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._tr_hist.clear()
        self._cci_prev = None
        self._buffer_up = 0.0
        self._buffer_dn = 0.0
        self._x = 0.0
        self._swap = 0.0
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_prev_high = None
        self._prev_prev_low = None
        self._exit_pending = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

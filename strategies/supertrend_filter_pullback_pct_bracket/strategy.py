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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-filter-pullback-pct-bracket"


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)`` with direction and line."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int | None]:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None, None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend, direction

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._prev: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value = 50.0

    @property
    def initialized(self) -> bool:
        return self._count >= self._period

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._avg_gain += gain
            self._avg_loss += loss
            if self._count == self._period:
                self._avg_gain /= self._period
                self._avg_loss /= self._period
                self._set_value()
        else:
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period
            self._set_value()
        self._prev = close

    def _set_value(self) -> None:
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))

    def reset(self) -> None:
        self._prev = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value = 50.0


class _MacdLine:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = 0.0


class _Hlc3Cci:
    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) >= self._length

    def update(self, hlc3: float) -> None:
        self._values.append(hlc3)
        if not self.initialized:
            return
        seq = list(self._values)
        mean = sum(seq) / len(seq)
        mad = sum(abs(x - mean) for x in seq) / len(seq)
        self.value = 0.0 if mad == 0.0 else (hlc3 - mean) / (0.015 * mad)

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0


class SupertrendFilterPullbackPctBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_factor: PositiveFloat = 3.0
    ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_buy_level: float = 50.0
    rsi_sell_level: float = 50.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    cci_length: PositiveInt = 20
    cci_buy_threshold: float = 200.0
    cci_sell_threshold: float = -200.0
    use_ema_filter: bool = True
    use_rsi_filter: bool = True
    use_macd_filter: bool = True
    use_cci_filter: bool = True
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class SupertrendFilterPullbackPctBracket(Strategy):
    """SuperTrend pullback entries with EMA/RSI/MACD/CCI and pct bracket.

    FMZ index 5362 (Supertrend-Advance-Strategy.md). Default Pine settings:
    ``option_ch=Pullback``, ``option_ts=Percentage`` (1% stop / 2% take), all
    filters enabled, ``tradeDirection=Both``. Pullback buy/sell uses
    ``crossunder(low[1], up_line)`` / ``crossover(high[1], down_line)`` with
    EMA200, RSI≥50/≤50, MACD line sign, and CCI ±200 gates. Pine date window
    omitted. Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.
    2026-08-21 review: clear stale ``_prev_up_line``/``_prev_down_line`` when
    SuperTrend side inactive (Pine ``na`` line).
    """

    def __init__(self, config: SupertrendFilterPullbackPctBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.atr_factor))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdLine(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._cci = _Hlc3Cci(int(config.cci_length))
        self._prev_low: float | None = None
        self._prev_prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_prev_high: float | None = None
        self._prev_up_line: float | None = None
        self._prev_down_line: float | None = None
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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = tp_hit = False
        if in_position:
            stop_hit, tp_hit = self._bracket_legs(high=high, low=low, is_long=is_long)
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if buy_sig is None or self._has_pending():
            return
        if tp_hit:
            is_long = is_short = False
        side = None
        if buy_sig and self.config.allow_long and not is_long and not is_short:
            side = OrderSide.BUY
        elif sell_sig and self.config.allow_short and not is_long and not is_short:
            side = OrderSide.SELL
        if tp_hit:
            # Close first; a same-bar entry opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        if long:
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
            self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct))
        else:
            self._stop_price = entry * (1.0 + float(self.config.stop_loss_pct))
            self._take_profit_price = entry * (1.0 - float(self.config.take_profit_pct))

    def _bracket_legs(self, *, high: float, low: float, is_long: bool) -> tuple[bool, bool]:
        """Return (stop_hit, take_profit_hit).

        After a restart without bracket state the levels are rebuilt from the actual
        average fill with the preset percentages; a net position without a strategy
        position record exits via the stop path.
        """
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True, False
            self._set_brackets(entry=entry, long=is_long)
        if is_long:
            return low <= self._stop_price, high >= self._take_profit_price
        return high >= self._stop_price, low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        line, direction = self._supertrend.update(high, low, close)
        self._ema.update_raw(close)
        self._rsi.update(close)
        self._macd.update(close)
        self._cci.update(hlc3)
        up_line = line if direction is not None and direction < 0 else None
        down_line = line if direction is not None and direction >= 0 else None
        buy_sig = sell_sig = False
        if (
            line is not None
            and direction is not None
            and self._ema.initialized
            and self._rsi.initialized
            and self._macd.initialized
            and self._cci.initialized
            and self._prev_low is not None
            and self._prev_prev_low is not None
            and self._prev_high is not None
            and self._prev_prev_high is not None
            and self._prev_up_line is not None
        ):
            ma_ok_long = (not self.config.use_ema_filter) or close > float(self._ema.value)
            ma_ok_short = (not self.config.use_ema_filter) or close < float(self._ema.value)
            rsi_ok_long = (not self.config.use_rsi_filter) or self._rsi.value >= self.config.rsi_buy_level
            rsi_ok_short = (not self.config.use_rsi_filter) or self._rsi.value <= self.config.rsi_sell_level
            macd_ok_long = (not self.config.use_macd_filter) or self._macd.line > 0.0
            macd_ok_short = (not self.config.use_macd_filter) or self._macd.line < 0.0
            cci_ok_long = (not self.config.use_cci_filter) or self._cci.value > self.config.cci_buy_threshold
            cci_ok_short = (not self.config.use_cci_filter) or self._cci.value < self.config.cci_sell_threshold
            if up_line is not None:
                pull_buy = (
                    self._prev_prev_low >= self._prev_up_line
                    and self._prev_low < up_line
                    and high > self._prev_high
                )
                buy_sig = pull_buy and ma_ok_long and rsi_ok_long and macd_ok_long and cci_ok_long
            if down_line is not None and self._prev_down_line is not None:
                pull_sell = (
                    self._prev_prev_high <= self._prev_down_line
                    and self._prev_high > down_line
                    and low < self._prev_low
                )
                sell_sig = pull_sell and ma_ok_short and rsi_ok_short and macd_ok_short and cci_ok_short
        self._prev_prev_low = self._prev_low
        self._prev_prev_high = self._prev_high
        self._prev_low = low
        self._prev_high = high
        if up_line is not None:
            self._prev_up_line = up_line
        else:
            self._prev_up_line = None
        if down_line is not None:
            self._prev_down_line = down_line
        else:
            self._prev_down_line = None
        if not trade:
            return None, None
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._set_brackets(entry=price, long=side == OrderSide.BUY)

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
        self._stop_price = self._take_profit_price = 0.0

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
        self._supertrend.reset()
        self._ema.reset()
        self._rsi.reset()
        self._macd.reset()
        self._cci.reset()
        self._prev_low = self._prev_prev_low = None
        self._prev_high = self._prev_prev_high = None
        self._prev_up_line = self._prev_down_line = None
        self._stop_price = self._take_profit_price = 0.0

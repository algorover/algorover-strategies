from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-flag-breakout-trail-flip"


class _PineSupertrend:
    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> tuple[float, int] | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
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

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        self.direction = direction
        return self.supertrend, self.direction

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


@dataclass
class _FlagSignals:
    bull_breakout: bool
    bear_breakout: bool


class _TrendGuardFlagFinder:
    """Pine TrendGuard flag breakout detector (FMZ 5358)."""

    def __init__(
        self,
        *,
        max_depth: float,
        max_flag: int,
        min_flag: int,
        pole_min: float,
        pole_max_len: int,
        pole_min_len: int,
        max_rally: float,
        max_flag_bear: int,
        min_flag_bear: int,
        pole_min_bear: float,
        pole_max_len_bear: int,
        pole_min_len_bear: int,
        reset_lookback: int = 10,
    ) -> None:
        self.max_depth = max_depth
        self.max_flag = max_flag
        self.min_flag = min_flag
        self.pole_min = pole_min
        self.pole_max_len = pole_max_len
        self.pole_min_len = pole_min_len
        self.max_rally = max_rally
        self.max_flag_bear = max_flag_bear
        self.min_flag_bear = min_flag_bear
        self.pole_min_bear = pole_min_bear
        self.pole_max_len_bear = pole_max_len_bear
        self.pole_min_len_bear = pole_min_len_bear
        self.reset_lookback = reset_lookback
        hist_len = max(pole_max_len, pole_max_len_bear, reset_lookback) + 2

        self._bar_index = -1
        self._highs: deque[float] = deque(maxlen=hist_len)
        self._lows: deque[float] = deque(maxlen=hist_len)

        self.base_high: float | None = None
        self.start_index = 0
        self.flag_length = 0
        self.base_low = 0.0
        self.low_index = 0
        self.flag_bool = False
        self.pole_low = 0.0
        self.pole_low_index = 0
        self._prev_flag = False

        self.flag_low_bear: float | None = None
        self.start_index_bear = 0
        self.flag_length_bear = 0
        self.flag_high = 0.0
        self.high_index = 0
        self.flag_bool_bear = False
        self.pole_high = 0.0
        self.pole_high_index = 0
        self._prev_bear_flag = False

        self._prev_base_high = 0.0
        self._prev_flag_low_bear = 0.0
        self._prev_flag_length = 0
        self._prev_flag_length_bear = 0
        self._prev_close: float | None = None

    def update(self, bar: Bar) -> _FlagSignals:
        self._bar_index += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close if self._prev_close is not None else close
        lower_close = close < prev_close
        higher_close = close > prev_close

        if self.base_high is None or high > self.base_high:
            self.base_high = high
            self.start_index = self._bar_index
            self.flag_length = 0
            self.base_low = low
            self.low_index = self._bar_index
        elif high <= self.base_high and low < self.base_low:
            self.base_low = low
            self.low_index = self._bar_index
        elif high <= self.base_high and self.low_index == self.start_index:
            self.base_low = low
            self.low_index = self._bar_index

        if self.flag_low_bear is None or low < self.flag_low_bear:
            self.flag_low_bear = low
            self.start_index_bear = self._bar_index
            self.flag_length_bear = 0
            self.flag_high = high
            self.high_index = self._bar_index
        elif low >= self.flag_low_bear and high > self.flag_high:
            self.flag_high = high
            self.high_index = self._bar_index
        elif low >= self.flag_low_bear and self.high_index == self.start_index_bear:
            self.flag_high = high
            self.high_index = self._bar_index

        find_depth = abs(((self.base_low / self.base_high) - 1.0) * 100.0)
        find_rally = abs(((self.flag_high / self.flag_low_bear) - 1.0) * 100.0)

        if (high < self.base_high and find_depth <= self.max_depth) or (
            high == self.base_high and lower_close
        ):
            self.flag_length += 1
        else:
            self.flag_length = 0

        if (low > self.flag_low_bear and find_rally <= self.max_rally) or (
            low == self.flag_low_bear and higher_close
        ):
            self.flag_length_bear += 1
        else:
            self.flag_length_bear = 0

        if high == self.base_high:
            for offset in range(self.pole_min_len, self.pole_max_len + 1):
                if offset > len(self._lows):
                    break
                pole_low = list(self._lows)[-offset]
                if ((high / pole_low) - 1.0) * 100.0 >= self.pole_min:
                    self.flag_bool = True
                    self.pole_low = pole_low
                    self.pole_low_index = self._bar_index - offset
                    break

        if low == self.flag_low_bear:
            for offset in range(self.pole_min_len_bear, self.pole_max_len_bear + 1):
                if offset > len(self._highs):
                    break
                pole_high = list(self._highs)[-offset]
                if abs(((low / pole_high) - 1.0) * 100.0) >= self.pole_min_bear:
                    self.flag_bool_bear = True
                    self.pole_high = pole_high
                    self.pole_high_index = self._bar_index - offset
                    break

        if find_depth >= self.max_depth or self.flag_length > self.max_flag:
            self.flag_bool = False
            self.flag_length = 0
            self.base_high = None
            self.start_index = self._bar_index
            self.low_index = self._bar_index
            self.base_low = low

        if find_rally >= self.max_rally or self.flag_length_bear > self.max_flag_bear:
            self.flag_bool_bear = False
            self.flag_length_bear = 0
            self.flag_low_bear = None
            self.start_index_bear = self._bar_index
            self.high_index = self._bar_index
            self.flag_high = high

        prev_base_high = self._prev_base_high
        if high > prev_base_high and self.flag_length < self.min_flag:
            self.base_high = high
            self.flag_length = 0
            self.start_index = self._bar_index
            self.low_index = self._bar_index
            self.base_low = low

        prev_flag_low_bear = self._prev_flag_low_bear
        if low < prev_flag_low_bear and self.flag_length_bear < self.min_flag_bear:
            self.flag_low_bear = low
            self.flag_length_bear = 0
            self.start_index_bear = self._bar_index
            self.high_index = self._bar_index
            self.flag_high = high

        flag = (
            self.flag_bool
            and self.flag_length < self.max_flag
            and find_depth < self.max_depth
            and self.flag_length >= self.min_flag
            and self.start_index - self.pole_low_index <= self.pole_max_len
        )
        bear_flag = (
            self.flag_bool_bear
            and self.flag_length_bear < self.max_flag_bear
            and find_rally < self.max_rally
            and self.flag_length_bear >= self.min_flag_bear
            and self.start_index_bear - self.pole_high_index <= self.pole_max_len_bear
        )

        plot_bo = (
            self._prev_flag
            and high > prev_base_high
            and self._prev_flag_length >= self.min_flag
            and self.flag_bool
        )
        plot_bd = (
            self._prev_bear_flag
            and low < prev_flag_low_bear
            and self._prev_flag_length_bear >= self.min_flag_bear
            and self.flag_bool_bear
        )

        if high > prev_base_high and self.flag_length >= self.min_flag and self.flag_bool:
            self.flag_length = 0
            self.base_high = high
            self.start_index = self._bar_index
            self.low_index = self._bar_index
            self.base_low = low

        if low < prev_flag_low_bear and self.flag_length_bear >= self.min_flag_bear and self.flag_bool_bear:
            self.flag_length_bear = 0
            self.flag_low_bear = low
            self.start_index_bear = self._bar_index
            self.high_index = self._bar_index
            self.flag_high = high

        recent_highs = list(self._highs)[-self.reset_lookback :] if self._highs else [high]
        recent_lows = list(self._lows)[-self.reset_lookback :] if self._lows else [low]
        highest = max(recent_highs) if recent_highs else high
        lowest = min(recent_lows) if recent_lows else low

        if find_depth >= self.max_depth or self.flag_length == self.max_flag:
            self.flag_bool = False
            self.base_high = highest
            self.start_index = self._bar_index
            self.low_index = self._bar_index
            self.base_low = low

        if find_rally >= self.max_rally or self.flag_length_bear == self.max_flag_bear:
            self.flag_bool_bear = False
            self.flag_low_bear = lowest
            self.start_index_bear = self._bar_index
            self.high_index = self._bar_index
            self.flag_high = high

        self._highs.append(high)
        self._lows.append(low)
        self._prev_flag = flag
        self._prev_bear_flag = bear_flag
        self._prev_base_high = self.base_high if self.base_high is not None else high
        self._prev_flag_low_bear = self.flag_low_bear if self.flag_low_bear is not None else low
        self._prev_flag_length = self.flag_length
        self._prev_flag_length_bear = self.flag_length_bear
        self._prev_close = close

        return _FlagSignals(bull_breakout=plot_bo, bear_breakout=plot_bd)

    def reset(self) -> None:
        self.__init__(
            max_depth=self.max_depth,
            max_flag=self.max_flag,
            min_flag=self.min_flag,
            pole_min=self.pole_min,
            pole_max_len=self.pole_max_len,
            pole_min_len=self.pole_min_len,
            max_rally=self.max_rally,
            max_flag_bear=self.max_flag_bear,
            min_flag_bear=self.min_flag_bear,
            pole_min_bear=self.pole_min_bear,
            pole_max_len_bear=self.pole_max_len_bear,
            pole_min_len_bear=self.pole_min_len_bear,
            reset_lookback=self.reset_lookback,
        )


class SupertrendFlagBreakoutTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 4.0
    max_flag_depth: PositiveFloat = 5.0
    max_flag_length: PositiveInt = 7
    min_flag_length: PositiveInt = 3
    prior_uptrend_min_pct: PositiveFloat = 3.0
    pole_max_length: PositiveInt = 13
    pole_min_length: PositiveInt = 7
    max_flag_rally: PositiveFloat = 5.0
    max_flag_length_bear: PositiveInt = 7
    min_flag_length_bear: PositiveInt = 3
    prior_downtrend_min_pct: PositiveFloat = 3.0
    pole_max_length_bear: PositiveInt = 13
    pole_min_length_bear: PositiveInt = 7
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class SupertrendFlagBreakoutTrailFlip(Strategy):
    """TrendGuard flag breakout filtered by SuperTrend with trail stop.

    FMZ index 5358 (超趋势增强旗形发现者An-Enhanced-Flag-Pattern-Recognition-Strategy-Integrating-with-SuperTrend.md).
    Pine enters on one-shot bull/bear flag breakouts when ``ta.supertrend`` direction
    agrees; exits via SuperTrend stop and opposite flagged entry. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: SupertrendFlagBreakoutTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._flags = _TrendGuardFlagFinder(
            max_depth=float(config.max_flag_depth),
            max_flag=int(config.max_flag_length),
            min_flag=int(config.min_flag_length),
            pole_min=float(config.prior_uptrend_min_pct),
            pole_max_len=int(config.pole_max_length),
            pole_min_len=int(config.pole_min_length),
            max_rally=float(config.max_flag_rally),
            max_flag_bear=int(config.max_flag_length_bear),
            min_flag_bear=int(config.min_flag_length_bear),
            pole_min_bear=float(config.prior_downtrend_min_pct),
            pole_max_len_bear=int(config.pole_max_length_bear),
            pole_min_len_bear=int(config.pole_min_length_bear),
        )
        self._supertrend = _PineSupertrend(
            int(config.supertrend_period),
            float(config.supertrend_factor),
        )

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        actions = self._advance(bar, trade=True)
        if actions is None:
            return

        bullish_entry, bearish_entry, st_line = actions
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        # SuperTrend line stop (indicator state only, so it survives a restart).
        stop_hit = (is_long and low <= st_line) or (is_short and high >= st_line)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        closing = False
        if is_long and bearish_entry and self.config.allow_long:
            closing, is_long = True, False
        if is_short and bullish_entry and self.config.allow_short:
            closing, is_short = True, False

        side = None
        if bullish_entry and self.config.allow_long and not is_long:
            side, closing = OrderSide.BUY, closing or is_short
        elif bearish_entry and self.config.allow_short and not is_short:
            side, closing = OrderSide.SELL, closing or is_long
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        flags = self._flags.update(bar)
        st = self._supertrend.update(high, low, close)
        if st is None:
            return None
        st_line, direction = st
        bullish_entry = flags.bull_breakout and direction < 0
        bearish_entry = flags.bear_breakout and direction > 0
        if not trade:
            return None
        return bullish_entry, bearish_entry, st_line

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        """Hook for clearing per-position state once the position is closed."""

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
        self._flags.reset()
        self._supertrend.reset()

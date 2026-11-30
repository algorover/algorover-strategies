from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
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

STRATEGY_SLUG = "supertrend-rsi-ema-pullback-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineSupertrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, float | None]:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return False, False, None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        basic_upper = middle + self.factor * self.atr
        basic_lower = middle - self.factor * self.atr
        if self.supertrend is None:
            self.upper_band = basic_upper
            self.lower_band = basic_lower
            self.supertrend = basic_upper
            self.direction = 1
            return False, False, self.supertrend

        assert self.upper_band is not None
        assert self.lower_band is not None
        assert previous_close is not None
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        previous_supertrend = self.supertrend
        self.lower_band = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        self.upper_band = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        if previous_supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        in_up = self.direction < 0
        in_down = self.direction > 0
        return in_up, in_down, self.supertrend


class SupertrendRsiEmaPullbackBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    strategy_mode: str = "Pullback"
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_buy_level: PositiveFloat = 50.0
    rsi_sell_level: PositiveFloat = 50.0
    ema_filter_enabled: bool = True
    rsi_filter_enabled: bool = True
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendRsiEmaPullbackBracket(Strategy):
    """SuperTrend with RSI/EMA filters, pullback entries, and pct bracket.

    FMZ index 5337 (SuperTrend-Basic-Strategy.md). Default ``Pullback`` mode uses
    ``crossunder(low[1], long)`` / ``crossover(high[1], short)`` with RSI and EMA
    gates; flat-only entries and 1% stop/limit exits. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``. Review 2026-08-21: Pullback crosses use
    ``crossunder(low[1], long)`` / ``crossover(high[1], short)`` (prior-bar series).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). Bracket
    levels stay anchored at the signal close; after a restart an open position without
    bracket state rebuilds them from the actual average entry price (or is closed when there
    is no strategy position record). A bracket hit latches (cancel open orders, keep closing
    reduce-only) until flat with nothing pending; no entry is placed on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart bracket rebuild and
    exit latch.
    """

    def __init__(self, config: SupertrendRsiEmaPullbackBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.strategy_mode not in {"Pullback", "Simple"}:
            raise ValueError("strategy_mode must be Pullback or Simple")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.atr_multiplier))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._long_pos = False
        self._short_pos = False
        self._prev_bar: tuple[float, float, float, float] | None = None
        self._prev_prev_bar: tuple[float, float, float, float] | None = None
        self._prev_long_line: float | None = None
        self._prev_short_line: float | None = None
        self._prev_long_pos = False
        self._prev_short_pos = False
        self._entry_price = 0.0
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
        signals = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_exit(is_long=is_long, high=high, low=low)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            self._reset_brackets()
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        if buy_signal and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)
        elif sell_signal and not is_long and not is_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        in_up, in_down, long_line = self._supertrend.update(high, low, close)
        stored_long_line = long_line if in_up else None
        stored_short_line = long_line if in_down else None
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        if long_line is None or not self._ema.initialized or not self._rsi.initialized:
            self._shift_bar_history(open_, high, low, close, stored_long_line, stored_short_line)
            self._prev_long_pos = self._long_pos
            self._prev_short_pos = self._short_pos
            return None

        short_line = stored_short_line
        long_active = in_up
        short_active = in_down
        if long_active:
            self._long_pos = True
            self._short_pos = False
        elif short_active:
            self._short_pos = True
            self._long_pos = False

        ema_val = float(self._ema.value)
        rsi_val = float(self._rsi.value) * 100.0
        ma_buy = close > ema_val if self.config.ema_filter_enabled else True
        ma_sell = close < ema_val if self.config.ema_filter_enabled else True
        rsi_buy = rsi_val >= float(self.config.rsi_buy_level) if self.config.rsi_filter_enabled else True
        rsi_sell = rsi_val <= float(self.config.rsi_sell_level) if self.config.rsi_filter_enabled else True

        buy_signal = sell_signal = False
        if (
            trade
            and self._prev_bar is not None
            and self._prev_prev_bar is not None
            and long_line is not None
        ):
            _, prev_high, prev_low, _ = self._prev_bar
            _, _, prev_prev_low, _ = self._prev_prev_bar
            _, prev_prev_high, _, _ = self._prev_prev_bar
            if self.config.strategy_mode == "Simple":
                buy_signal = long_active and not self._prev_long_pos and rsi_buy and ma_buy
                sell_signal = short_active and not self._prev_short_pos and rsi_sell and ma_sell
            else:
                fin_pull_buy = (
                    self._prev_long_line is not None
                    and _crossed_under(prev_prev_low, self._prev_long_line, prev_low, long_line)
                    and long_active
                    and high > prev_high
                )
                fin_pull_sell = (
                    short_line is not None
                    and self._prev_short_line is not None
                    and _crossed_over(prev_prev_high, self._prev_short_line, prev_high, short_line)
                    and short_active
                    and low < prev_low
                )
                buy_signal = fin_pull_buy and rsi_buy and ma_buy
                sell_signal = fin_pull_sell and rsi_sell and ma_sell

        self._shift_bar_history(open_, high, low, close, stored_long_line, stored_short_line)
        self._prev_long_pos = self._long_pos
        self._prev_short_pos = self._short_pos
        if not trade:
            return None
        return buy_signal, sell_signal

    def _shift_bar_history(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        long_line: float | None,
        short_line: float | None,
    ) -> None:
        self._prev_prev_bar = self._prev_bar
        self._prev_bar = (open_, high, low, close)
        self._prev_long_line = long_line
        self._prev_short_line = short_line

    def _bracket_exit(self, *, is_long: bool, high: float, low: float) -> bool:
        """Percent bracket from the entry; rebuilt from the actual average entry after a restart."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            entry = self._position_avg()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _set_brackets(self, side: OrderSide, price: float) -> None:
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        take_pct = float(self.config.take_profit_pct) / 100.0
        self._entry_price = price
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - stop_pct)
            self._take_profit_price = price * (1.0 + take_pct)
        else:
            self._stop_price = price * (1.0 + stop_pct)
            self._take_profit_price = price * (1.0 - take_pct)

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._set_brackets(side, price)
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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._reset_brackets()

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _highestbars(values: deque[float], length: int) -> int:
    window = list(values)[-length:]
    max_val = max(window)
    for offset in range(len(window) - 1, -1, -1):
        if window[offset] == max_val:
            return offset - (len(window) - 1)
    return 0


def _lowestbars(values: deque[float], length: int) -> int:
    window = list(values)[-length:]
    min_val = min(window)
    for offset in range(len(window) - 1, -1, -1):
        if window[offset] == min_val:
            return offset - (len(window) - 1)
    return 0


def _aroon_up(highs: deque[float], period: int) -> float | None:
    lookback = period + 1
    if len(highs) < lookback:
        return None
    bars = _highestbars(highs, lookback)
    return 100.0 * (bars + period) / period


def _aroon_down(lows: deque[float], period: int) -> float | None:
    lookback = period + 1
    if len(lows) < lookback:
        return None
    bars = _lowestbars(lows, lookback)
    return 100.0 * (bars + period) / period


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class AroonDualCrossLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_upper_long: PositiveInt = 56
    length_lower_long: PositiveInt = 20
    length_upper_short: PositiveInt = 17
    length_lower_short: PositiveInt = 55
    lower_long_min: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 20
    warmup_days: PositiveInt = 90


class AroonDualCrossLong(Strategy):
    """Aroon dual-parameter crossover state machine (default long only).

    FMZ index 3103 (Momentum-Trend-Following-Strategy.md). Executable Pine
    uses Aroon crossovers only; plotted ASH is display-only. Default
    ``tradeDirection=Long``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-13: logic review; crossover state machine matches Pine.
    """

    def __init__(self, config: AroonDualCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            int(config.length_upper_long),
            int(config.length_lower_long),
            int(config.length_upper_short),
            int(config.length_lower_short),
        )
        self._highs: deque[float] = deque(maxlen=max_len + 5)
        self._lows: deque[float] = deque(maxlen=max_len + 5)
        self._prev_upper_long = 0.0
        self._prev_lower_long = 0.0
        self._prev_upper_short = 0.0
        self._prev_lower_short = 0.0
        self._in_long_trade = False
        self._in_short_trade = False
        self._long_signal = False
        self._short_signal = False
        self._entry_price = 0.0
        self._hold_bars = 0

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
        events = self._advance(bar, trade=True)
        if events is None or self._has_pending():
            return

        close = bar.close.as_double()
        long_cond, long_close, short_cond, short_close = events
        allow_long = self.config.allow_long
        allow_short = self.config.allow_short

        if long_cond:
            self._long_signal = True
        if long_close:
            self._long_signal = False
        if short_cond:
            self._short_signal = True
        if short_close:
            self._short_signal = False

        if self._flatten_if_risk_exit(
            close,
            is_long=self._in_long_trade,
            is_short=self._in_short_trade,
        ):
            self._in_long_trade = False
            self._in_short_trade = False
            return

        if not self._in_short_trade and not self._in_long_trade and short_cond and allow_short:
            self._enter(OrderSide.SELL, close)
            self._in_short_trade = True
            self._in_long_trade = False
            return

        if not self._in_short_trade and not self._in_long_trade and long_cond and allow_long:
            self._enter(OrderSide.BUY, close)
            self._in_long_trade = True
            self._in_short_trade = False
            return

        if self._in_short_trade and not self._in_long_trade and long_cond and allow_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_risk_state()
            self._enter(OrderSide.BUY, close)
            self._in_short_trade = False
            self._in_long_trade = True
            return

        if self._in_long_trade and not self._in_short_trade and short_cond and allow_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_risk_state()
            self._enter(OrderSide.SELL, close)
            self._in_short_trade = True
            self._in_long_trade = False
            return

        if self._in_long_trade and not self._in_short_trade and long_close:
            if self._short_signal and allow_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
                self._enter(OrderSide.SELL, close)
                self._in_long_trade = False
                self._in_short_trade = True
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
                self._in_long_trade = False
                self._in_short_trade = False
            return

        if self._in_short_trade and not self._in_long_trade and short_close:
            if self._long_signal and allow_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
                self._enter(OrderSide.BUY, close)
                self._in_short_trade = False
                self._in_long_trade = True
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
                self._in_short_trade = False
                self._in_long_trade = False

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)

        upper_long = _aroon_up(self._highs, int(self.config.length_upper_long))
        lower_long = _aroon_down(self._lows, int(self.config.length_lower_long))
        upper_short = _aroon_up(self._highs, int(self.config.length_upper_short))
        lower_short = _aroon_down(self._lows, int(self.config.length_lower_short))

        if (
            upper_long is None
            or lower_long is None
            or upper_short is None
            or lower_short is None
        ):
            return None

        long_cond = long_close = short_cond = short_close = False
        if trade:
            long_cond = (
                _crossed_over(
                    self._prev_upper_long,
                    self._prev_lower_long,
                    upper_long,
                    lower_long,
                )
                and lower_long >= float(self.config.lower_long_min)
                and self.config.allow_long
            )
            long_close = _crossed_under(
                self._prev_upper_long,
                self._prev_lower_long,
                upper_long,
                lower_long,
            )
            short_cond = (
                _crossed_under(
                    self._prev_upper_short,
                    self._prev_lower_short,
                    upper_short,
                    lower_short,
                )
                and self.config.allow_short
            )
            short_close = _crossed_over(
                self._prev_upper_short,
                self._prev_lower_short,
                upper_short,
                lower_short,
            )

        self._prev_upper_long = upper_long
        self._prev_lower_long = lower_long
        self._prev_upper_short = upper_short
        self._prev_lower_short = lower_short

        if not trade:
            return None
        return long_cond, long_close, short_cond, short_close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            self._clear_risk_state()
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
            self._mark_entry(price)

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="aroon-dual-cross-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aroon-dual-cross-long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_upper_long = 0.0
        self._prev_lower_long = 0.0
        self._prev_upper_short = 0.0
        self._prev_lower_short = 0.0
        self._in_long_trade = False
        self._in_short_trade = False
        self._long_signal = False
        self._short_signal = False
        self._clear_risk_state()

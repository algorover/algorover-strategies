from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stoch_k(highs: deque[float], lows: deque[float], close: float, length: int) -> float:
    window_high = max(highs)
    window_low = min(lows)
    span = window_high - window_low
    if span == 0.0:
        return 50.0
    return 100.0 * (close - window_low) / span


class BbStochCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 5
    stoch_oversold: PositiveFloat = 20.0
    stoch_overbought: PositiveFloat = 80.0
    take_profit_pct: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 60


class BbStochCrossBracketFlip(Strategy):
    """Bollinger and smoothed stochastic crossover reversal brackets.

    FMZ index 5662 (震荡突破策略Reversal-Breakout-Strategy.md). Long on close crossing
    above lower BB with smoothed stoch K crossing above 20; short on upper BB crossunder
    with K crossing below 80. Brackets from Pine 50/3 pip tick literals scaled to
    ``take_profit_pct``/``stop_loss_pct``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-21: stoch K SMA window fixed to ``smoothK`` bars (not ``smoothK+1``).
    """

    def __init__(self, config: BbStochCrossBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        stoch_len = int(config.stoch_length)
        smooth = int(config.stoch_smooth_k)
        self._highs: deque[float] = deque(maxlen=stoch_len)
        self._lows: deque[float] = deque(maxlen=stoch_len)
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._raw_k_hist: deque[float] = deque(maxlen=smooth)
        self._basis_sma = SimpleMovingAverage(int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_k: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._is_long_entry = True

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._refresh_brackets_from_position(long=is_long)

        if is_long and (close <= self._stop_price or close >= self._take_profit_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and (close >= self._stop_price or close <= self._take_profit_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._is_long_entry = True
            self._set_brackets(close, long=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._is_long_entry = False
            self._set_brackets(close, long=False)
            self._enter(OrderSide.SELL, close)

    def _set_brackets(self, close: float, *, long: bool) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._entry_price = close
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
        else:
            self._entry_price = close
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)

    def _refresh_brackets_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._entry_price = entry
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._basis_sma.update_raw(close)

        long_sig = short_sig = False
        if len(self._highs) < int(self.config.stoch_length) or not self._basis_sma.initialized:
            self._store_prev(close, None, None, None)
            return long_sig, short_sig

        closes = list(self._closes)
        mean = sum(closes) / len(closes)
        variance = sum((x - mean) ** 2 for x in closes) / len(closes)
        dev = float(self.config.bb_mult) * sqrt(variance)
        basis = float(self._basis_sma.value)
        upper = basis + dev
        lower = basis - dev

        raw_k = _pine_stoch_k(self._highs, self._lows, close, int(self.config.stoch_length))
        self._raw_k_hist.append(raw_k)
        if len(self._raw_k_hist) < int(self.config.stoch_smooth_k):
            self._store_prev(close, lower, upper, None)
            return long_sig, short_sig
        k_val = sum(self._raw_k_hist) / len(self._raw_k_hist)

        if (
            trade
            and self._prev_close is not None
            and self._prev_lower is not None
            and self._prev_upper is not None
            and self._prev_k is not None
        ):
            long_sig = _crossed_over(self._prev_close, self._prev_lower, close, lower) and _crossed_over(
                self._prev_k,
                float(self.config.stoch_oversold),
                k_val,
                float(self.config.stoch_oversold),
            )
            short_sig = _crossed_under(self._prev_close, self._prev_upper, close, upper) and _crossed_under(
                self._prev_k,
                float(self.config.stoch_overbought),
                k_val,
                float(self.config.stoch_overbought),
            )

        self._store_prev(close, lower, upper, k_val)
        return long_sig, short_sig

    def _store_prev(
        self,
        close: float,
        lower: float | None,
        upper: float | None,
        k_val: float | None,
    ) -> None:
        self._prev_close = close
        if lower is not None:
            self._prev_lower = lower
        if upper is not None:
            self._prev_upper = upper
        if k_val is not None:
            self._prev_k = k_val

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

    def _qty(self, price: float):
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
                strategy_slug="bb-stoch-cross-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stoch-cross-bracket-flip",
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k_hist.clear()
        self._basis_sma.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._prev_k = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

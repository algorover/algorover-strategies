from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbUpperAdxFadeLongBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 33
    bb_multiplier: PositiveFloat = 2.0
    adx_smooth_length: PositiveInt = 4
    adx_fast_length: PositiveInt = 8
    adx_slow_length: PositiveInt = 15
    take_profit_pct: PositiveFloat = 0.8
    stop_loss_pct: PositiveFloat = 0.4
    warmup_days: PositiveInt = 30


class BbUpperAdxFadeLongBracket(Strategy):
    """Long fade when price crosses back below the upper Bollinger band with ADX filter.

    FMZ index 5673 (顺势突破ADX过滤交易策略Momentum-Breakout-Strategy-with-ADX-Filter.md).
    Executable Pine only defines ``crossunder(close, upper) and adx8 < adx15`` with
    ``strategy.entry(..., true, ...)`` — a long entry despite the id name. Bracket
    profit/loss Pine points 800/400 converted to 0.8%/0.4%. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbUpperAdxFadeLongBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = int(config.bb_length) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._tr_window: deque[float] = deque(maxlen=int(config.adx_smooth_length))
        self._plus_window: deque[float] = deque(maxlen=int(config.adx_smooth_length))
        self._minus_window: deque[float] = deque(maxlen=int(config.adx_smooth_length))
        self._adx_fast = ExponentialMovingAverage(int(config.adx_fast_length))
        self._adx_slow = ExponentialMovingAverage(int(config.adx_slow_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_close_sig: float | None = None
        self._prev_upper: float | None = None
        self._entry_price = 0.0
        self._vol_stop = 0.0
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        if is_long:
            self._refresh_bracket_from_position(long=True)
            if self._bracket_hit(high, low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
                is_long = False
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        if signals["entry"] and not is_long:
            self._enter(OrderSide.BUY, close)
            self._arm_bracket(close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close_sig = self._prev_close_sig
        prev_upper = self._prev_upper
        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        closes = list(self._closes)
        basis = sum(closes[-bb_len:]) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len)
        upper = basis + float(self.config.bb_multiplier) * dev
        adx_fast, adx_slow = self._update_adx_pair(high, low, close)
        if adx_fast is None or adx_slow is None or prev_close_sig is None:
            self._prev_close_sig = close
            self._prev_upper = upper
            return None
        entry = (
            prev_upper is not None
            and crossed_under(prev_close_sig, prev_upper, close, upper)
            and adx_fast < adx_slow
        )
        self._prev_close_sig = close
        self._prev_upper = upper
        if not trade:
            return None
        return {"entry": entry}

    def _update_adx_pair(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None]:
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if prev_high is None or prev_low is None or prev_close is None:
            return None, None

        true_range = max(
            high - low,
            abs(high - prev_close),
            abs(low - prev_close),
        )
        up_move = high - prev_high
        down_move = prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        smooth_len = int(self.config.adx_smooth_length)
        self._tr_window.append(true_range)
        self._plus_window.append(plus_dm)
        self._minus_window.append(minus_dm)
        if len(self._tr_window) < smooth_len:
            return None, None
        tr = sum(self._tr_window) / smooth_len
        if tr == 0.0:
            return None, None
        plus = 100.0 * sum(self._plus_window) / smooth_len / tr
        minus = 100.0 * sum(self._minus_window) / smooth_len / tr
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._adx_fast.update_raw(dx)
        self._adx_slow.update_raw(dx)
        if not self._adx_fast.initialized or not self._adx_slow.initialized:
            return None, None
        return float(self._adx_fast.value), float(self._adx_slow.value)

    def _arm_bracket(self, entry: float) -> None:
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        self._vol_stop = entry * (1.0 - stop_pct)
        self._take_profit = entry * (1.0 + tp_pct)

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._vol_stop <= 0.0:
            return False
        return low <= self._vol_stop or high >= self._take_profit

    def _refresh_bracket_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        self._entry_price = entry
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if long:
            self._vol_stop = entry * (1.0 - stop_pct)
            self._take_profit = entry * (1.0 + tp_pct)

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._vol_stop = 0.0
        self._take_profit = 0.0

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
                strategy_slug="bb-upper-adx-fade-long-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-adx-fade-long-bracket",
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
        self._closes.clear()
        self._tr_window.clear()
        self._plus_window.clear()
        self._minus_window.clear()
        self._adx_fast.reset()
        self._adx_slow.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_close_sig = None
        self._prev_upper = None
        self._clear_bracket()

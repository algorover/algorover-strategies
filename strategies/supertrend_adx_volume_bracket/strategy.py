from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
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


class _ClassicSuperTrendLine:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> float | None:
        raw_up = (high + low) / 2.0 - self.multiplier * atr
        raw_down = (high + low) / 2.0 + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self.up, self.down, self.trend
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self.trend = 1
        elif prior_trend == 1 and close < prior_up:
            self.trend = -1
        self.prev_close = close
        return self.up if self.trend == 1 else self.down

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class _PineV4Adx:
    """ADX from FMZ 3099 Pine: recursive smoothed TR/DM and SMA(DX, len)."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.adx: float | None = None
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_close = 0.0
        self._dx_values: deque[float] = deque(maxlen=length)

    @property
    def initialized(self) -> bool:
        return self.adx is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = max(
            high - low,
            abs(high - self._prev_close),
            abs(low - self._prev_close),
        )
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = max(up_move, 0.0) if up_move > down_move else 0.0
        minus_dm = max(down_move, 0.0) if down_move > up_move else 0.0

        self._smoothed_tr += tr - self._smoothed_tr / self.length
        self._smoothed_plus += plus_dm - self._smoothed_plus / self.length
        self._smoothed_minus += minus_dm - self._smoothed_minus / self.length

        if self._smoothed_tr == 0.0:
            self.adx = None
        else:
            di_plus = 100.0 * self._smoothed_plus / self._smoothed_tr
            di_minus = 100.0 * self._smoothed_minus / self._smoothed_tr
            denom = di_plus + di_minus
            if denom == 0.0:
                self.adx = None
            else:
                dx = 100.0 * abs(di_plus - di_minus) / denom
                self._dx_values.append(dx)
                self.adx = (
                    sum(self._dx_values) / self.length
                    if len(self._dx_values) == self.length
                    else None
                )

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

    def reset(self) -> None:
        self.adx = None
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_close = 0.0
        self._dx_values.clear()


STRATEGY_SLUG = "supertrend-adx-volume-bracket"


class SupertrendAdxVolumeBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_multiplier: PositiveFloat = 2.0
    st_atr_period: PositiveInt = 10
    adx_length: PositiveInt = 14
    adx_momentum_threshold: PositiveFloat = 25.0
    long_take_profit_pct: PositiveFloat = 1.0
    short_take_profit_pct: PositiveFloat = 1.0
    long_stop_loss_pct: PositiveFloat = 0.5
    short_stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendAdxVolumeBracket(Strategy):
    """SuperTrend side, ADX filter, volume and candle confirm, percent brackets.

    FMZ index 3099 (The-Momentum-Tracking-and-Trend-Strategy.md). Long when
    ``close > supertrend``, red candle, rising volume, and ``ADX > 25``; short
    symmetric with green candle. Take-profit brackets refresh while the entry condition
    holds. Intraday session square-off omitted (24/7 crypto). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-13: logic review; entry directions match Pine long/short.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The percent stop (``long/short_stop_loss_pct``) is armed
    on every bar from the actual average entry price, not only after a repeated entry
    condition, so a restart or a missing bracket never leaves the position unprotected;
    it cancels open orders and closes reduce-only through a latch until flat with nothing
    pending. An opposite signal closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, always-armed stop from
    avg_px_open with exit latch, close-then-open flip.
    """

    def __init__(self, config: SupertrendAdxVolumeBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= pct < 100:
                raise ValueError("stop loss percentages must be at least 0.1 and below 100")
        if config.short_take_profit_pct >= 100:
            raise ValueError("short_take_profit_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(config.st_atr_period, ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicSuperTrendLine(float(config.st_multiplier))
        self._adx = _PineV4Adx(int(config.adx_length))
        self._prev_volume = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position:
            self._clear_brackets()
        stop_hit = in_position and self._stop_hit(close, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_cond, short_cond = signals

        if is_long:
            if short_cond:
                self._flip(OrderSide.SELL, close)
            elif long_cond:
                self._set_brackets_long(close)
            elif self._brackets_hit_long(close):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            return

        if is_short:
            if long_cond:
                self._flip(OrderSide.BUY, close)
            elif short_cond:
                self._set_brackets_short(close)
            elif self._brackets_hit_short(close):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            return

        if long_cond:
            self._enter(OrderSide.BUY, close)
        elif short_cond:
            self._enter(OrderSide.SELL, close)

    def _flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill on the completed bar close."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            return close * 100.0 <= entry * (100.0 - float(self.config.long_stop_loss_pct))
        return close * 100.0 >= entry * (100.0 + float(self.config.short_stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = float(bar.volume)

        self._atr.update_raw(high, low, close)
        line = None
        if self._atr.initialized:
            line = self._supertrend.update(high, low, close, self._atr.value)
        self._adx.update(high, low, close)

        long_cond = short_cond = False
        if trade and line is not None and self._adx.initialized:
            vol_ok = volume > self._prev_volume
            adx_ok = float(self._adx.adx) > float(self.config.adx_momentum_threshold)
            st_long = close > line
            st_short = close < line
            red = close < open_
            green = close > open_
            long_cond = st_long and red and vol_ok and adx_ok
            short_cond = st_short and green and vol_ok and adx_ok

        self._prev_volume = volume
        return (long_cond, short_cond) if trade else None

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _set_brackets_long(self, close: float) -> None:
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return
        avg = self._average_entry()
        if avg is None:
            return
        tp_pct = float(self.config.long_take_profit_pct) / 100.0
        sl_pct = float(self.config.long_stop_loss_pct) / 100.0
        self._tp_price = avg * (1.0 + tp_pct)
        self._sl_price = avg * (1.0 - sl_pct)

    def _set_brackets_short(self, close: float) -> None:
        if not self.portfolio.is_net_short(self.config.instrument_id):
            return
        avg = self._average_entry()
        if avg is None:
            return
        tp_pct = float(self.config.short_take_profit_pct) / 100.0
        sl_pct = float(self.config.short_stop_loss_pct) / 100.0
        self._tp_price = avg * (1.0 - tp_pct)
        self._sl_price = avg * (1.0 + sl_pct)

    def _brackets_hit_long(self, close: float) -> bool:
        return self._tp_price > 0.0 and (close >= self._tp_price or close <= self._sl_price)

    def _brackets_hit_short(self, close: float) -> bool:
        return self._tp_price > 0.0 and (close <= self._tp_price or close >= self._sl_price)

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._atr.reset()
        self._supertrend.reset()
        self._adx.reset()
        self._prev_volume = 0.0
        self._clear_brackets()

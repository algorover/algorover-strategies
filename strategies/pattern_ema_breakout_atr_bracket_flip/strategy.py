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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pattern-ema-breakout-atr-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class PatternEmaBreakoutAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    ema_cross_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    volume_ma_length: PositiveInt = 20
    volume_filter_mult: PositiveFloat = 1.2
    volume_filter_enabled: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PatternEmaBreakoutAtrBracketFlip(Strategy):
    """Pattern breakout fusion with EMA filter and symmetric ATR brackets.

    FMZ index 4163 (Multi-Dimensional-Technical-Indicator-Fusion-Trend-Breakthrough-Strategy.md).
    Long on double bottom, right shoulder, or 50-bar high breakout above EMA50 with optional
    volume filter; short on double top, left shoulder, or 50-bar low breakdown. Brackets at
    entry ± 1.5 ATR. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-18: double-bottom uses Pine ``ta.cross(ema, close)`` (EMA crosses over close).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens the new
    side only in ``on_position_closed`` once flat with nothing pending; brackets are seeded
    only for a submitted entry. The entry-fixed ATR stop is the loss exit; stop and take-
    profit hits latch reduce-only closes until flat with nothing pending. After a restart
    without bracket state the entry ATR is unknown, so the position is closed; a net
    position without a strategy position record is also closed.
    """

    def __init__(self, config: PatternEmaBreakoutAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._ema_cross = ExponentialMovingAverage(int(config.ema_cross_length))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=50)
        self._lows: deque[float] = deque(maxlen=50)
        self._prev_close: float | None = None
        self._prev_ema_cross: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._deferred_atr = 0.0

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
        signals = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        tp_hit = in_position and not risk_hit and self._take_profit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit or tp_hit:
            self._reset_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig, atr_val = signals
        close = bar.close.as_double()
        if long_sig and not is_long and atr_val is not None:
            if is_short:
                self._flip(OrderSide.BUY, close, atr_val)
            else:
                self._open(OrderSide.BUY, close, atr_val)
        elif short_sig and not is_short and atr_val is not None:
            if is_long:
                self._flip(OrderSide.SELL, close, atr_val)
            else:
                self._open(OrderSide.SELL, close, atr_val)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # Restart without bracket state: the entry ATR is unknown, so close.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _open(self, side: OrderSide, close: float, atr_val: float) -> None:
        if self._enter(side, close):
            self._set_brackets(close, atr_val, long=side == OrderSide.BUY)

    def _flip(self, side: OrderSide, price: float, atr_val: float = 0.0) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._reset_brackets()
        self._deferred_entry = (side, price)
        self._deferred_atr = atr_val
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, self._deferred_atr)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_ema_cross = self._prev_ema_cross

        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)
        self._ema_cross.update_raw(close)
        self._volume_ma.update_raw(volume)
        self._atr.update(high, low, close)

        if not (
            len(self._highs) >= 50
            and len(self._lows) >= 50
            and self._ema.initialized
            and self._ema_cross.initialized
            and self._volume_ma.initialized
            and self._atr.value is not None
            and prev_close is not None
            and prev_ema_cross is not None
        ):
            if self._ema_cross.initialized:
                self._prev_ema_cross = float(self._ema_cross.value)
            self._prev_close = close
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        ema_val = float(self._ema.value)
        ema_cross = float(self._ema_cross.value)
        highest20 = max(highs[-20:])
        highest50 = max(highs[-50:])
        lowest20 = min(lows[-20:])
        lowest50 = min(lows[-50:])
        head = max(highs[-30:])
        shoulder_high = max(highs[-20:-10]) if len(highs) >= 20 else 0.0

        cross_up = _crossed_over(prev_close, prev_ema_cross, close, ema_cross)
        cross_ema_over_close = _crossed_over(prev_ema_cross, prev_close, ema_cross, close)
        double_top = highest20 == highest50 and cross_up
        double_bottom = lowest20 == lowest50 and cross_ema_over_close
        left_shoulder = shoulder_high < head
        right_shoulder = shoulder_high < head and cross_up
        breakout_up = close > highest50 and close > ema_val
        breakout_down = close < lowest50 and close < ema_val

        vol_ok = True
        if self.config.volume_filter_enabled:
            vol_ok = volume > float(self._volume_ma.value) * float(self.config.volume_filter_mult)

        long_sig = (double_bottom or right_shoulder or breakout_up) and vol_ok
        short_sig = (double_top or left_shoulder or breakout_down) and vol_ok

        self._prev_close = close
        self._prev_ema_cross = ema_cross
        if not trade:
            return None
        return long_sig, short_sig, float(self._atr.value)

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        dist = atr_val * float(self.config.atr_multiplier)
        if long:
            self._stop_price = entry - dist
            self._take_profit_price = entry + dist
        else:
            self._stop_price = entry + dist
            self._take_profit_price = entry - dist

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_ema_cross = None
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
        self._deferred_atr = 0.0

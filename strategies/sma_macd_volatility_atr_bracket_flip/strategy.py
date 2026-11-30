from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


STRATEGY_SLUG = "sma-macd-volatility-atr-bracket-flip"


class SmaMacdVolatilityAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_length: PositiveInt = 9
    long_ma_length: PositiveInt = 21
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    atr_take_mult: PositiveFloat = 4.0
    volume_ma_length: PositiveInt = 20
    volatility_threshold: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaMacdVolatilityAtrBracketFlip(Strategy):
    """SMA cross with MACD, volume and volatility filter plus ATR brackets.

    FMZ index 4008 (多指标趋势追踪策略-Multi-Indicator-Trend-Following-Strategy.md).
    Long on SMA9/21 bullish cross with MACD above signal, volume above its MA and ATR/close
    below threshold; short mirrors. Fixed ATR stop 2× and take 4× at entry (trailing off by
    default). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. V3: managed capital-fraction
    sizing, close-first reversals and latched reduce-only bracket exits rebuilt from the
    actual average entry after a restart.
    """

    def __init__(self, config: SmaMacdVolatilityAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.short_ma_length >= config.long_ma_length:
            raise ValueError("short_ma_length must be less than long_ma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = SimpleMovingAverage(int(config.short_ma_length))
        self._long_ma = SimpleMovingAverage(int(config.long_ma_length))
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._atr = _WilderAtr(int(config.atr_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._prev_short = 0.0
        self._prev_long = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_exit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not self._restore_brackets(long=is_long):
                # Restart without bracket state that cannot be rebuilt: never hold unprotected.
                bracket_exit = True
            else:
                bracket_exit = self._bracket_hit(long=is_long, high=high, low=low)
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        atr_val = self._atr.value
        if long_sig and not is_long and atr_val is not None:
            self._flip_or_enter(OrderSide.BUY, close, atr_val, opposite_open=is_short)
        elif short_sig and not is_short and atr_val is not None:
            self._flip_or_enter(OrderSide.SELL, close, atr_val, opposite_open=is_long)

    def _flip_or_enter(
        self, side: OrderSide, price: float, atr_val: float, *, opposite_open: bool,
    ) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, price, atr_val)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._set_brackets(price, atr_val, long=side == OrderSide.BUY)
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._set_brackets(price, atr_val, long=side == OrderSide.BUY)
        self._enter(side, price)

    def _restore_brackets(self, *, long: bool) -> bool:
        """Rebuild missing brackets from the actual average entry price and current ATR."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr_val = self._atr.value
        if not positions or atr_val is None or atr_val <= 0.0:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_brackets(entry, float(atr_val), long=long)
        return self._stop_price > 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._clear_brackets()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        sl_dist = float(self.config.atr_stop_mult) * atr_val
        tp_dist = float(self.config.atr_take_mult) * atr_val
        if long:
            self._stop_price = entry - sl_dist
            self._take_profit_price = entry + tp_dist
        else:
            self._stop_price = entry + sl_dist
            self._take_profit_price = entry - tp_dist

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update(high, low, close)
        self._volumes.append(volume)
        if not (
            self._short_ma.initialized
            and self._long_ma.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._atr.value is not None
            and len(self._volumes) == self._volumes.maxlen
        ):
            if self._short_ma.initialized and self._long_ma.initialized:
                self._prev_short = float(self._short_ma.value)
                self._prev_long = float(self._long_ma.value)
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        short_val = float(self._short_ma.value)
        long_val = float(self._long_ma.value)
        signal_line = float(self._macd_signal.value)
        vol_ma = sum(self._volumes) / len(self._volumes)
        volatility = self._atr.value / close if close > 0.0 else 0.0
        long_sig = (
            _crossed_over(self._prev_short, self._prev_long, short_val, long_val)
            and macd_line > signal_line
            and volume > vol_ma
            and volatility < float(self.config.volatility_threshold)
        )
        short_sig = (
            _crossed_under(self._prev_short, self._prev_long, short_val, long_val)
            and macd_line < signal_line
            and volume > vol_ma
            and volatility < float(self.config.volatility_threshold)
        )
        self._prev_short, self._prev_long = short_val, long_val
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        else:
            self._clear_brackets()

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-ma-revert-atr-bracket-flip"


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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdMaRevertAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 90
    use_sma_ma: bool = False
    atr_length: PositiveInt = 30
    atr_multiplier: PositiveFloat = 10.0
    macd_fast_length: PositiveInt = 24
    macd_slow_length: PositiveInt = 78
    macd_signal_length: PositiveInt = 15
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MacdMaRevertAtrBracketFlip(Strategy):
    """MACD cross with price-vs-MA mean-reversion filter and ATR stop bracket flip.

    FMZ index 3974 (Multi-Indicator-Fusion-Mean-Reversion-Trend-Following-Strategy.md).
    Long on MACD cross up when close below MA; short on MACD cross down when close above MA.
    Stop at entry close ± ATR×multiplier. Source ``period: 3h`` unsupported on Binance →
    ``1-HOUR-LAST-EXTERNAL``; lengths scaled 3× (30→90, 10→30, MACD 8/26/5→24/78/15).

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The ATR stop exit latches (cancel
    open orders, keep closing reduce-only) until actually flat with nothing pending.
    After a restart without a recorded stop, the stop is rebuilt from the actual
    average entry price ± current ATR × multiplier (or the position is closed when that
    is not possible).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe ATR stop and exit latch.
    """

    def __init__(self, config: MacdMaRevertAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.atr_multiplier) < 0.1:
            raise ValueError("atr_multiplier must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        if config.use_sma_ma:
            self._ma = SimpleMovingAverage(int(config.ma_length))
        else:
            self._ma = ExponentialMovingAverage(int(config.ma_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._stop_price = 0.0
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        low = bar.low.as_double()
        high = bar.high.as_double()
        stop_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        atr_val = self._atr.value
        if long_sig and not is_long and atr_val is not None:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short and atr_val is not None:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._stop_price = 0.0
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """ATR stop from entry; rebuilt from the actual average entry after a restart."""
        if self._stop_price <= 0.0:
            self._stop_price = self._rebuild_stop(is_long)
            if self._stop_price <= 0.0:
                # Net position without a recoverable stop: exit rather than hold unprotected.
                return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _rebuild_stop(self, is_long: bool) -> float:
        avg = self._avg_entry()
        atr_val = self._atr.value
        if avg <= 0.0 or atr_val is None:
            return 0.0
        distance = float(self.config.atr_multiplier) * atr_val
        stop = avg - distance if is_long else avg + distance
        return stop if stop > 0.0 else 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._ma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update(high, low, close)
        if not (
            self._ma.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._atr.value is not None
            and prev_macd is not None
            and prev_signal is not None
        ):
            if self._macd_fast.initialized and self._macd_slow.initialized:
                macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
                self._macd_signal.update_raw(macd_line)
                if self._macd_signal.initialized:
                    signal_line = float(self._macd_signal.value)
                    self._prev_macd = macd_line
                    self._prev_signal = signal_line
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        ma_val = float(self._ma.value)
        long_sig = crossed_over(prev_macd, prev_signal, macd_line, signal_line) and close < ma_val
        short_sig = crossed_under(prev_macd, prev_signal, macd_line, signal_line) and close > ma_val
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
        atr_val = float(self._atr.value)
        if side == OrderSide.BUY:
            self._stop_price = price - float(self.config.atr_multiplier) * atr_val
        else:
            self._stop_price = price + float(self.config.atr_multiplier) * atr_val

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

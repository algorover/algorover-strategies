from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-rsi-bb-atr-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return
            self.value = sum(self._pending) / self.length
            return
        self.value = ((self.length - 1) * self.value + tr) / self.length


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaCrossRsiBbAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 54
    ema_slow_length: PositiveInt = 126
    sma_trend_length: PositiveInt = 1200
    rsi_length: PositiveInt = 84
    bb_length: PositiveInt = 120
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 84
    take_profit_mult: PositiveFloat = 2.0
    stop_loss_mult: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossRsiBbAtrBracketFlip(Strategy):
    """EMA cross with SMA trend, RSI, BB basis, and ATR bracket.

    FMZ index 5747 (Advanced-Trend-Capturing-EMA-Crossover-Multi-Indicator-Confirmation-Trading-Strategy.md).
    Long on fast/slow EMA cross with close above SMA200, RSI>50, and above BB basis; short
    mirrored. Bracket at entry ± ATR multiples. Source ``period: 10m`` unsupported on Binance
    → ``1-HOUR-LAST-EXTERNAL``; bar lengths rescaled 10m→1h (×6).
    Changelog 2026-08-21: Fix REAL_BUG — TF remap lengths were ÷6; use round(pine×6).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the source notional fraction of
    account balance). An opposite signal, or a signal on a take-profit bar, closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with no
    pending orders. An ATR stop breach cancels open orders and closes reduce-only through a
    persistent latch with no entry until flat. A position without armed brackets (e.g. after
    a restart) rebuilds them from the actual average entry price and current ATR, or is
    closed through the latch when that is impossible.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop exit latch and restart bracket rebuild.
    """

    def __init__(self, config: EmaCrossRsiBbAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_mult < 0.1:
            raise ValueError("stop_loss_mult must be >= 0.1")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._sma_trend = SimpleMovingAverage(int(config.sma_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        pending = self._has_pending()
        stop_hit = False
        take_profit_hit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not pending and not self._restore_brackets(is_long):
                stop_hit = True
            elif self._stop_price > 0.0:
                stop_hit = self._stop_hit(high, low, is_long)
                take_profit_hit = not stop_hit and self._take_profit_hit(high, low, is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            pending = False
        if take_profit_hit:
            self._clear_brackets()
            is_long = is_short = False
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if in_position and (take_profit_hit or (side is not None and not pending)):
            # Close first; the replacement entry opens only once actually flat.
            if side is not None and not pending:
                self._clear_brackets()
                self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is None or pending:
            return
        self._open(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        if not self._enter(side, price):
            return
        self._arm_brackets(long=side == OrderSide.BUY, entry=price,
                           atr_val=float(self._atr.value or 0.0))

    def _arm_brackets(self, *, long: bool, entry: float, atr_val: float) -> None:
        stop = atr_val * float(self.config.stop_loss_mult)
        target = atr_val * float(self.config.take_profit_mult)
        if long:
            self._stop_price, self._take_profit_price = entry - stop, entry + target
        else:
            self._stop_price, self._take_profit_price = entry + stop, entry - target

    def _restore_brackets(self, is_long: bool) -> bool:
        """Rebuild missing brackets (e.g. after a restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the caller
        fails closed through the exit latch.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = max((float(p.avg_px_open) for p in positions), default=0.0)
        if entry <= 0.0 or not self._atr.initialized:
            return False
        self._arm_brackets(long=is_long, entry=entry, atr_val=float(self._atr.value))
        return self._stop_price > 0.0

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _bb_basis(self) -> float | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        return sum(self._closes) / len(self._closes)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma_trend.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)
        self._closes.append(close)
        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        self._prev_fast = fast
        self._prev_slow = slow
        basis = self._bb_basis()
        if (
            not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or not self._sma_trend.initialized
            or not self._rsi.initialized
            or not self._atr.initialized
            or basis is None
            or prev_fast is None
            or prev_slow is None
        ):
            return False, False
        if not trade:
            return False, False
        rsi = float(self._rsi.value) * 100.0
        long_sig = (
            crossed_over(prev_fast, prev_slow, fast, slow)
            and close > float(self._sma_trend.value)
            and rsi > 50.0
            and close > basis
        )
        short_sig = (
            crossed_under(prev_fast, prev_slow, fast, slow)
            and close < float(self._sma_trend.value)
            and rsi < 50.0
            and close < basis
        )
        return long_sig, short_sig

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _take_profit_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        return high >= self._take_profit_price if is_long else low <= self._take_profit_price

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
        self._closes.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

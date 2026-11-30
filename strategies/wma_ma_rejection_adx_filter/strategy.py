from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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

STRATEGY_SLUG = "wma-ma-rejection-adx-filter"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self.length:
            return None
        weights = range(1, self.length + 1)
        self.value = sum(v * w for v, w in zip(self._values, weights)) / sum(weights)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _WmaAdx:
    """Pine manual ADX with ``ta.wma`` smoothing (FMZ 3384 source)."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._plus_dm = _Wma(length)
        self._minus_dm = _Wma(length)
        self._tr = _Wma(length)
        self._adx = _Wma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        prev_close = self._prev_close
        assert prev_close is not None
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        plus_s = self._plus_dm.update(plus_dm)
        minus_s = self._minus_dm.update(minus_dm)
        tr_s = self._tr.update(tr)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if plus_s is None or minus_s is None or tr_s is None or tr_s == 0.0:
            return
        di_plus = 100.0 * plus_s / tr_s
        di_minus = 100.0 * minus_s / tr_s
        denom = di_plus + di_minus
        dx = 0.0 if denom == 0.0 else abs(di_plus - di_minus) / denom * 100.0
        adx_val = self._adx.update(dx)
        if adx_val is None:
            return
        self.adx = adx_val
        self._initialized = True

    def reset(self) -> None:
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._tr.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class WmaMaRejectionAdxFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 10
    slow_ma_length: PositiveInt = 50
    average_ma_length: PositiveInt = 20
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WmaMaRejectionAdxFilter(Strategy):
    """WMA rejection entries filtered by WMA-smoothed ADX; slow-WMA close exits.

    FMZ index 3384 — MA-Rejection-Strategy-with-ADX-Filter.md. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``. Fast/slow/average MAs are ``ta.wma``; ADX uses manual
    WMA-smoothed DI (not Wilder). Long when rejection level confirmed and
    ``crossover(fast, average)`` with ``adx > threshold``; exit on
    ``crossunder(close, slow)``. Short is symmetric. Pine runs long entry/exit before
    short entry/exit on the same bar.

    Changelog 2026-08-14: initial port.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry to ``on_position_closed`` once flat with nothing
    pending; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending; a net position without a
    strategy position record (for example after a restart) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: WmaMaRejectionAdxFilterConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _Wma(int(config.fast_ma_length))
        self._slow = _Wma(int(config.slow_ma_length))
        self._average = _Wma(int(config.average_ma_length))
        self._adx = _WmaAdx(int(config.adx_length))
        self._prev_fast: float | None = None
        self._prev_average: float | None = None
        self._prev_close: float | None = None
        self._prev_slow: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        long_entry, long_exit, short_entry, short_exit = signals
        # Pine runs the long block before the short block; entry and exit per side.
        side = None
        if self.config.allow_long and long_entry and not is_long:
            side = OrderSide.BUY
        elif self.config.allow_short and short_entry and not is_short:
            side = OrderSide.SELL
        if side is not None and in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        exit_long = self.config.allow_long and long_exit and is_long and not long_entry
        exit_short = self.config.allow_short and short_exit and is_short and not short_entry
        if exit_long or exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_average = self._prev_average
        prev_close = self._prev_close
        prev_slow = self._prev_slow

        fast = self._fast.update(close)
        slow = self._slow.update(close)
        average = self._average.update(close)
        self._adx.update(high, low, close)

        if (
            fast is None
            or slow is None
            or average is None
            or not self._adx.initialized
            or prev_fast is None
            or prev_average is None
            or prev_close is None
            or prev_slow is None
        ):
            self._prev_fast = fast
            self._prev_average = average
            self._prev_close = close
            self._prev_slow = slow
            return None

        potential_long = low < slow and close > slow
        potential_short = high > slow and close < slow
        confirmed_long = potential_long and close > fast
        confirmed_short = potential_short and close < fast
        long_entry = (
            confirmed_long
            and crossed_over(prev_fast, prev_average, fast, average)
            and self._adx.adx > float(self.config.adx_threshold)
        )
        short_entry = (
            confirmed_short
            and crossed_under(prev_fast, prev_average, fast, average)
            and self._adx.adx > float(self.config.adx_threshold)
        )
        long_exit = crossed_under(prev_close, prev_slow, close, slow)
        short_exit = crossed_over(prev_close, prev_slow, close, slow)

        self._prev_fast = fast
        self._prev_average = average
        self._prev_close = close
        self._prev_slow = slow
        if not trade:
            return None
        return long_entry, long_exit, short_entry, short_exit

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Added loss exit: completed-bar breach of stop_loss_pct from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._average.reset()
        self._adx.reset()
        self._prev_fast = self._prev_average = self._prev_close = self._prev_slow = None
        self._exit_pending = False
        self._deferred_entry = None

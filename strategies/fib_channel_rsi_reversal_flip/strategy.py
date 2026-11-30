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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self.period:
            self._up += gain
            self._down += loss
            if self._count == self.period:
                self._up /= self.period
                self._down /= self.period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self.period - 1) + gain) / self.period
        self._down = (self._down * (self.period - 1) + loss) / self.period
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up / self._down))

    def reset(self) -> None:
        self.__init__(self.period)


STRATEGY_SLUG = "fib-channel-rsi-reversal-flip"


class FibChannelRsiReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 233
    kc_length: PositiveInt = 89
    kc_multiplier: PositiveInt = 2
    fib_level: PositiveFloat = 4.236
    rsi_length: PositiveInt = 14
    rsi_long_min: PositiveFloat = 60.0
    rsi_short_max: PositiveFloat = 40.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FibChannelRsiReversalFlip(Strategy):
    """Fibonacci Keltner band cross with RSI filter and midline exit.

    FMZ index 3449 (Fibonacci-Channel-Based-Candlestick-Reversal-Trading-Strategy.md).
    Pine WMA(233) on ``hl2`` builds Keltner ATR bands; outer Fib level 4.236
    gates entries: long on ``crossover(hl2, fbUpper3)`` with ``rsi(hl2,14)>60``,
    short on ``crossunder(hl2, fbLower3)`` with ``rsi<40``; ``close_all`` on
    ``crossover/under(hl2, ma)``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces Pine default sizing.

    Changelog 2026-08-14: initial port; Pine execution order entry then exit.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite
    signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders
    (the flip takes precedence over a same-bar midline exit). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FibChannelRsiReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        ma_len = int(config.ma_length)
        kc_len = int(config.kc_length)
        self._hl2s: deque[float] = deque(maxlen=ma_len + 5)
        self._trs: deque[float] = deque(maxlen=kc_len + 5)
        self._prev_close: float | None = None
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_hl2 = 0.0
        self._prev_ma = 0.0
        self._prev_fb_upper = 0.0
        self._prev_fb_lower = 0.0
        self._ma = 0.0
        self._fb_upper = 0.0
        self._fb_lower = 0.0
        self._ready = False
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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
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

        long_sig, short_sig, exit_sig = signals
        # Long needs an upper-band cross-over and short a lower-band cross-under: never both.
        if long_sig or short_sig:
            side = OrderSide.BUY if long_sig else OrderSide.SELL
            if in_position and not ((side == OrderSide.BUY and is_long) or (
                side == OrderSide.SELL and is_short
            )):
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (side, close)
                self.close_all_positions(trade_id, reduce_only=True)
                return
            if not in_position:
                self._enter(side, close)
                return
        if exit_sig and in_position:
            self.close_all_positions(trade_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0

        prev_hl2 = self._prev_hl2 if self._ready else hl2
        prev_ma = self._prev_ma if self._ready else 0.0
        prev_upper = self._prev_fb_upper if self._ready else 0.0
        prev_lower = self._prev_fb_lower if self._ready else 0.0

        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        self._hl2s.append(hl2)
        self._trs.append(tr)
        self._rsi.update(hl2)

        ma_len = int(self.config.ma_length)
        kc_len = int(self.config.kc_length)
        if len(self._hl2s) < ma_len or len(self._trs) < kc_len or not self._rsi.initialized:
            self._prev_hl2 = hl2
            return None

        hl2_window = list(self._hl2s)[-ma_len:]
        weights = range(1, ma_len + 1)
        ma = sum(v * w for v, w in zip(hl2_window, weights, strict=True)) / sum(weights)
        atr = sum(list(self._trs)[-kc_len:]) / kc_len
        kc_upper = ma + self.config.kc_multiplier * atr
        kc_lower = ma - self.config.kc_multiplier * atr
        fib = float(self.config.fib_level)
        fb_upper = ma + fib * (kc_upper - ma)
        fb_lower = ma - fib * (ma - kc_lower)

        long_sig = (
            self._ready
            and _crossed_over(prev_hl2, prev_upper, hl2, fb_upper)
            and self._rsi.value > float(self.config.rsi_long_min)
        )
        short_sig = (
            self._ready
            and _crossed_under(prev_hl2, prev_lower, hl2, fb_lower)
            and self._rsi.value < float(self.config.rsi_short_max)
        )
        exit_sig = self._ready and (
            _crossed_over(prev_hl2, prev_ma, hl2, ma) or _crossed_under(prev_hl2, prev_ma, hl2, ma)
        )

        self._prev_hl2 = hl2
        self._prev_ma = ma
        self._prev_fb_upper = fb_upper
        self._prev_fb_lower = fb_lower
        self._ma = ma
        self._fb_upper = fb_upper
        self._fb_lower = fb_lower
        self._ready = True
        return long_sig, short_sig, exit_sig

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
        self._hl2s.clear()
        self._trs.clear()
        self._prev_close = None
        self._rsi.reset()
        self._prev_hl2 = 0.0
        self._prev_ma = 0.0
        self._prev_fb_upper = 0.0
        self._prev_fb_lower = 0.0
        self._ma = 0.0
        self._fb_upper = 0.0
        self._fb_lower = 0.0
        self._ready = False
        self._exit_pending = False
        self._deferred_entry = None

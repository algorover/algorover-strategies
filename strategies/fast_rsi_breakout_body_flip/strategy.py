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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._sum = 0.0
        self._count = 0
        self.value = 0.0
        self.initialized = False

    def update(self, sample: float) -> None:
        if not self.initialized:
            self._sum += sample
            self._count += 1
            if self._count == self.period:
                self.value = self._sum / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + sample) / self.period

    def reset(self) -> None:
        self.__init__(self.period)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._up = _Rma(period)
        self._down = _Rma(period)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        self._up.update(max(change, 0.0))
        self._down.update(max(-change, 0.0))
        if not (self._up.initialized and self._down.initialized):
            return
        self.initialized = True
        if self._down.value == 0.0:
            self.value = 100.0
        elif self._up.value == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up.value / self._down.value))

    def reset(self) -> None:
        self.__init__(self.period)


STRATEGY_SLUG = "fast-rsi-breakout-body-flip"


class FastRsiBreakoutBodyFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_limit: PositiveInt = 30
    rsi_bars: PositiveInt = 2
    body_ema_period: PositiveInt = 60
    use_minmax: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FastRsiBreakoutBodyFlip(Strategy):
    """Fast RSI streak plus EMA body filter with optional min/max continuation.

    FMZ index 4590 — 快速RSI指标突破交易策略Fast-RSI-Breakout-Trading-Strategy.md
    (Noro Fast RSI v1.3). Long on a red bar when fast RSI stays below the limit
    for ``rsi_bars``, body exceeds EMA(body)/4, and the book is flat or close is
    below average; short is the green-bar mirror. Optional min/max continuation
    (default off). Exit when RSI leaves the extreme, the bar color aligns with
    the position, and body exceeds EMA(body)/2. Source ``period: 2d`` is not on
    Binance → ``1-DAY-LAST-EXTERNAL``; bar-count lengths rescaled ×2
    (RSI 7→14, rsi_bars 1→2, body EMA 30→60). Date-range inputs omitted.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite
    signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FastRsiBreakoutBodyFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._body_ema = ExponentialMovingAverage(int(config.body_ema_period))
        self._overbought: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._oversold: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._prev_bar_dir: int | None = None
        self._prev_min: float | None = None
        self._prev_max: float | None = None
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
        long_sig, short_sig, exit_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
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

        long_sig = long_sig and self.config.allow_long
        short_sig = short_sig and self.config.allow_short
        # Long needs a red bar and short a green bar, so at most one fires per bar.
        if (long_sig or short_sig) and not self._has_pending():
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool]:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._rsi.update(close)
        body = abs(close - open_px)
        self._body_ema.update_raw(body)
        candle_min = min(close, open_px)
        candle_max = max(close, open_px)
        bar_dir = 1 if close > open_px else (-1 if close < open_px else 0)
        if not (self._rsi.initialized and self._body_ema.initialized):
            self._prev_bar_dir = bar_dir
            self._prev_min = candle_min
            self._prev_max = candle_max
            return False, False, False
        uplimit = 100.0 - float(self.config.rsi_limit)
        dnlimit = float(self.config.rsi_limit)
        self._overbought.append(1 if self._rsi.value > uplimit else 0)
        self._oversold.append(1 if self._rsi.value < dnlimit else 0)
        if not trade:
            self._prev_bar_dir = bar_dir
            self._prev_min = candle_min
            self._prev_max = candle_max
            return False, False, False
        uprsi = len(self._overbought) >= int(self.config.rsi_bars) and all(self._overbought)
        dnrsi = len(self._oversold) >= int(self.config.rsi_bars) and all(self._oversold)
        emabody = float(self._body_ema.value)
        avg = self._avg_px()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        under_avg = avg is None or close < avg
        over_avg = avg is None or close > avg
        up1 = bar_dir == -1 and under_avg and dnrsi and body > emabody / 4.0
        dn1 = bar_dir == 1 and over_avg and uprsi and body > emabody / 4.0
        up2 = (
            self.config.use_minmax
            and self._prev_min is not None
            and self._prev_bar_dir is not None
            and candle_min < self._prev_min
            and bar_dir == -1
            and self._prev_bar_dir == -1
        )
        dn2 = (
            self.config.use_minmax
            and self._prev_max is not None
            and self._prev_bar_dir is not None
            and candle_max > self._prev_max
            and bar_dir == 1
            and self._prev_bar_dir == 1
        )
        exit_sig = (
            (
                (is_long and self._rsi.value > dnlimit and bar_dir == 1)
                or (is_short and self._rsi.value < uplimit and bar_dir == -1)
            )
            and body > emabody / 2.0
        )
        self._prev_bar_dir = bar_dir
        self._prev_min = candle_min
        self._prev_max = candle_max
        return up1 or up2, dn1 or dn2, exit_sig

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._rsi.reset()
        self._body_ema.reset()
        self._overbought.clear()
        self._oversold.clear()
        self._prev_bar_dir = None
        self._prev_min = None
        self._prev_max = None
        self._exit_pending = False
        self._deferred_entry = None

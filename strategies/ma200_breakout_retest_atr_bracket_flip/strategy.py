from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma200-breakout-retest-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Ma200BreakoutRetestAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 200
    retest_lookback: PositiveInt = 5
    atr_period: PositiveInt = 14
    risk_factor: PositiveFloat = 1.0
    warmup_days: PositiveInt = 210
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ma200BreakoutRetestAtrBracketFlip(Strategy):
    """MA200 breakout plus same-bar retest with symmetric ATR brackets.

    FMZ index 5249 (自适应波动突破回撤交易策略-Adaptive-Volatility-Breakout-
    Retest-Trading-Strategy.md). Long when ``crossover(close, sma200)`` and
    ``lowest(low, 5) <= sma200`` on the same bar; short symmetric. Brackets at
    ``close +/- atr * risk_factor``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. MA200 needs >90 daily bars in the backtest window;
    honest zero fills expected on ``backtest.days=90``.
    Changelog 2026-08-20: same-bar ATR bracket check after entry matches Pine
    ``strategy.exit`` on the signal bar.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces balance-based sizing). An
    opposite signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders; the new
    side's ATR bracket is set when it is opened. A same-side signal re-anchors the
    bracket as in the source. After a restart without bracket state the bracket is
    rebuilt from the actual average entry price and the current ATR (or the position is
    closed if either is unavailable). Every exit latches (cancel open orders, keep
    closing reduce-only) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: Ma200BreakoutRetestAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.risk_factor < 0.01:
            raise ValueError("risk_factor must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.ma_period))
        self._atr = AverageTrueRange(int(config.atr_period))
        lookback = int(config.retest_lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bar_high = 0.0
        self._bar_low = 0.0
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
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bar_high, self._bar_low = high, low
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(high, low, is_long=is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if exit_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if not self._atr.initialized:
            return

        if long_sig:
            if is_long:
                self._set_brackets(close, is_long=True)  # source re-anchors on a new signal
                return
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig:
            if is_short:
                self._set_brackets(close, is_long=False)
                return
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._lows.append(low)
        self._highs.append(high)
        self._atr.update_raw(high, low, close)
        self._sma.update_raw(close)
        long_sig = short_sig = False
        lookback = int(self.config.retest_lookback)
        if (
            trade
            and self._sma.initialized
            and len(self._lows) >= lookback
            and len(self._highs) >= lookback
        ):
            sma_val = float(self._sma.value)
            if self._prev_close is not None and self._prev_sma is not None:
                breakout_up = _crossed_over(self._prev_close, self._prev_sma, close, sma_val)
                breakout_down = _crossed_under(self._prev_close, self._prev_sma, close, sma_val)
                retest_up = breakout_up and min(self._lows) <= sma_val
                retest_down = breakout_down and max(self._highs) >= sma_val
                long_sig = breakout_up and retest_up
                short_sig = breakout_down and retest_down
        if self._sma.initialized:
            self._prev_close = close
            self._prev_sma = float(self._sma.value)
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if long:
            if self._stop_price > 0.0 and low <= self._stop_price:
                return True
            if self._take_profit_price > 0.0 and high >= self._take_profit_price:
                return True
        else:
            if self._stop_price > 0.0 and high >= self._stop_price:
                return True
            if self._take_profit_price > 0.0 and low <= self._take_profit_price:
                return True
        return False

    def _set_brackets(self, anchor: float, *, is_long: bool) -> None:
        distance = float(self._atr.value) * float(self.config.risk_factor)
        if is_long:
            self._stop_price = anchor - distance
            self._take_profit_price = anchor + distance
        else:
            self._stop_price = anchor + distance
            self._take_profit_price = anchor - distance

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """ATR bracket exit; rebuilds a missing bracket from the actual average fill."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0 or not self._atr.initialized:
                # No strategy position record or no ATR: exit rather than hold unprotected.
                return True
            self._set_brackets(entry, is_long=is_long)
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        is_long = side == OrderSide.BUY
        self._set_brackets(price, is_long=is_long)
        # Source strategy.exit also applies on the signal bar once the entry has filled.
        trade_id = self.config.instrument_id
        filled = self.portfolio.is_net_long(trade_id) if is_long else self.portfolio.is_net_short(trade_id)
        if filled and self._bracket_hit(long=is_long, high=self._bar_high, low=self._bar_low):
            self._clear_brackets()
            self._latch_exit(True)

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
        self._sma.reset()
        self._atr.reset()
        self._lows.clear()
        self._highs.clear()
        self._prev_close = None
        self._prev_sma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

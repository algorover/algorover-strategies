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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-order-block-ema-bracket"
MIN_STOP_LOSS_PCT = 0.001


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfOrderBlockEmaBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ob_length: PositiveInt = 42
    profit_pct: PositiveFloat = 0.08955
    stop_loss_pct: PositiveFloat = 0.04477
    ema_fast: PositiveInt = 50
    ema_slow: PositiveInt = 200
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfOrderBlockEmaBracket(Strategy):
    """Order-block breakout with SMA trend change and hourly EMA filter brackets.

    FMZ index 4016 — Multi-Timeframe-Trend-Following-and-Order-Block-Quantitative-Trading-Strategy.md.
    Executable Pine: mid-range order block, ``ta.crossover(close, sma)`` trend flag, 1h EMA50/200
    filter via ``request.security(..., \"60\", ...)``, percent take-profit/stop on average entry.
    Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3-HOUR). HTF EMA feed stays 1h.
    2026-08-18 review: ``ob_length`` rescaled ``14@3h`` → ``42@1h`` for order block / SMA window.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    percent bracket is armed only for an approved entry; bracket exits latch: cancel
    open orders and keep closing reduce-only until actually flat. After a restart
    without bracket state the bracket is rebuilt from the average entry.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MtfOrderBlockEmaBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.stop_loss_pct) < MIN_STOP_LOSS_PCT:
            raise ValueError(f"stop_loss_pct must be >= {MIN_STOP_LOSS_PCT}")
        if config.ema_fast >= config.ema_slow:
            raise ValueError("ema_fast must be less than ema_slow")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        sl = int(config.ob_length)
        self._closes: deque[float] = deque(maxlen=sl + 1)
        self._highs: deque[float] = deque(maxlen=sl)
        self._lows: deque[float] = deque(maxlen=sl)
        self._sma = SimpleMovingAverage(sl)
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
        self._fast = ExponentialMovingAverage(int(config.ema_fast))
        self._slow = ExponentialMovingAverage(int(config.ema_slow))
        self._htf_fast = 0.0
        self._htf_slow = 0.0
        self._htf_ready = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signal = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._clear_brackets()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or exit_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return
        if signal == 1 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == -1 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self, bar: Bar) -> int:
        buy_signal, sell_signal = self._advance(bar, trade=True)
        if not self._htf_ready:
            return 0
        if buy_signal and self._htf_fast > self._htf_slow:
            return 1
        if sell_signal and self._htf_fast < self._htf_slow:
            return -1
        return 0

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent bracket; after a restart it is rebuilt from the actual average entry."""
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._set_pct_brackets(entry=avg, long=is_long)
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if self._fast.initialized and self._slow.initialized:
            self._htf_fast = float(self._fast.value)
            self._htf_slow = float(self._slow.value)
            self._htf_ready = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._sma.update_raw(close)
        buy_signal = sell_signal = False
        if (
            trade
            and self._sma.initialized
            and len(self._highs) >= int(self.config.ob_length)
            and self._prev_close is not None
            and self._prev_sma is not None
        ):
            highest = max(self._highs)
            lowest = min(self._lows)
            mid = (highest + lowest) / 2.0
            order_block = highest if close > mid else lowest
            trend_up = self._prev_close <= self._prev_sma and close > float(self._sma.value)
            trend_down = self._prev_close >= self._prev_sma and close < float(self._sma.value)
            buy_signal = trend_up and close > order_block
            sell_signal = trend_down and close < order_block
        self._prev_close = close
        self._prev_sma = float(self._sma.value) if self._sma.initialized else None
        return buy_signal, sell_signal

    def _set_pct_brackets(self, *, entry: float, long: bool) -> None:
        profit = float(self.config.profit_pct) / 100.0
        stop = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry * (1.0 + profit)
            self._stop_price = entry * (1.0 - stop)
        else:
            self._take_profit_price = entry * (1.0 - profit)
            self._stop_price = entry * (1.0 + stop)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
        else:
            stop_hit = self._stop_price > 0.0 and high >= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._set_pct_brackets(entry=price, long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._sma.reset()
        self._prev_close = None
        self._prev_sma = None
        self._fast.reset()
        self._slow.reset()
        self._htf_fast = 0.0
        self._htf_slow = 0.0
        self._htf_ready = False
        self._clear_brackets()

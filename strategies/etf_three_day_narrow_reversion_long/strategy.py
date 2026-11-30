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


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


STRATEGY_SLUG = "etf-three-day-narrow-reversion-long"


class EtfThreeDayNarrowReversionLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_ema_length: PositiveInt = 33
    entry_ema_length: PositiveInt = 1
    exit_ema_length: PositiveInt = 1
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EtfThreeDayNarrowReversionLong(Strategy):
    """Long-only Connors 3-day narrowing mean reversion.

    FMZ index 4851 (海龟交易三日反转策略Turtle-Trading-3-Day-Reversion-Strategy.md).
    Enter long when close is above the 200 EMA, below the 5 EMA, and highs/lows narrow
    for three consecutive sessions (today through two days ago vs prior highs/lows).
    Exit on close crossing above the exit EMA (default 5). Title references turtle trading
    but executable Pine is the ETF 3-day reversion model only. Source ``period: 10m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 10m klines). EMA lengths rescaled by
    10/60.
    Review 2026-08-20: TF remap 10m→1h with length rescale per §4.0.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only when flat with nothing pending. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage below the actual average entry price, then latches (cancel open
    orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: EtfThreeDayNarrowReversionLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trend_ema: float | None = None
        self._entry_ema: float | None = None
        self._exit_ema: float | None = None
        self._highs: deque[float] = deque(maxlen=4)
        self._lows: deque[float] = deque(maxlen=4)
        self._prev_close: float | None = None
        self._prev_exit_ema: float | None = None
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
        state = self._advance(bar, trade=True)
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
            is_long = in_position = False
        if state is None:
            return
        if is_long and state["exit_signal"]:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if in_position or self._has_pending():
            return
        if state["entry_signal"]:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_exit_ema = self._prev_exit_ema
        self._trend_ema = _ema_next(self._trend_ema, close, int(self.config.trend_ema_length))
        self._entry_ema = _ema_next(self._entry_ema, close, int(self.config.entry_ema_length))
        self._exit_ema = _ema_next(self._exit_ema, close, int(self.config.exit_ema_length))
        self._highs.append(high)
        self._lows.append(low)
        ready = (
            self._trend_ema is not None
            and self._entry_ema is not None
            and self._exit_ema is not None
            and len(self._highs) == 4
            and len(self._lows) == 4
        )
        entry_signal = False
        exit_signal = False
        if ready:
            highs = list(self._highs)
            lows = list(self._lows)
            narrowing = (
                highs[-1] < highs[-2]
                and lows[-1] < lows[-2]
                and highs[-2] < highs[-3]
                and lows[-2] < lows[-3]
                and highs[-3] < highs[-4]
                and lows[-3] < lows[-4]
            )
            entry_signal = (
                close > self._trend_ema
                and close < self._entry_ema
                and narrowing
            )
            if prev_close is not None and prev_exit_ema is not None:
                exit_signal = _crossed_over(
                    prev_close,
                    prev_exit_ema,
                    close,
                    self._exit_ema,
                )
        self._prev_close = close
        self._prev_exit_ema = self._exit_ema
        if not ready:
            return None
        return {"entry_signal": entry_signal, "exit_signal": exit_signal}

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._trend_ema = None
        self._entry_ema = None
        self._exit_ema = None
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_exit_ema = None
        self._exit_pending = False
        self._deferred_entry = None

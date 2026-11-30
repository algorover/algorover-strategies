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


STRATEGY_SLUG = "larry-williams-sma-ema-breakout-bracket-flip"


class LarryWilliamsSmaEmaBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_short_length: PositiveInt = 9
    ema_inter_length: PositiveInt = 21
    take_profit_pct: PositiveFloat = 0.15
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LarryWilliamsSmaEmaBreakoutBracketFlip(Strategy):
    """Larry Williams SMA/EMA breakout with percent bracket exits.

    FMZ index 5489 (跨越移动平均线的莱瑞威廉姆斯策略Larry-Williams-Moving-Average-Crossover-Strategy.md).
    Executable Pine: SMA9/EMA21 trend streak plus prior-bar extreme breakout; long when
    ``tendencia_alta``, short when ``tendencia_baixa`` (including ``close > low[1]`` as
    written). Bracket exits at 15% gain / 5% loss plus SMA[1] touch. Source daily →
    ``1-DAY-LAST-EXTERNAL``. Market entries replace Pine stop entries (bar backtest).

    Changelog 2026-08-21: evaluate entry streaks on SMA/EMA updated with the current
    bar close (was one bar late on ``mm_short``).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 0.30 maps to ``order_fraction``
    0.30 at venue leverage 1). An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The source 5% close-checked stop (with the 15% target and SMA
    touch) is the loss exit; an exit latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending. After a restart without a recorded entry price, the
    brackets are rebuilt from the actual average entry price (``avg_px_open``); a position
    without a strategy position record is closed.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: LarryWilliamsSmaEmaBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_short_length))
        self._ema = ExponentialMovingAverage(int(config.ema_inter_length))
        self._sma_hist: deque[float] = deque(maxlen=3)
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._entry_price = 0.0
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = is_short = in_position = blocked = False
        if trade:
            # A deferred flip entry belongs to the bar that produced it only.
            self._deferred_entry = None
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)
            in_position = is_long or is_short
            if in_position and self._entry_price <= 0.0 and not self._exit_pending:
                # Restart without a recorded entry: rebuild brackets from the actual fill.
                self._restore_entry()
            exit_hit = in_position and self._entry_price > 0.0 and self._exit_hit(
                high, low, close, is_long=is_long, is_short=is_short,
            )
            if self._exit_pending or exit_hit:
                self._entry_price = 0.0
                blocked = self._latch_exit(in_position)
                is_long = is_short = in_position = False

        self._sma.update_raw(close)
        self._ema.update_raw(close)
        ready = (
            self._sma.initialized
            and self._ema.initialized
            and len(self._sma_hist) >= 2
            and self._prev_high > 0.0
        )
        if trade and ready and not blocked and not self._has_pending():
            mm_short = float(self._sma.value)
            mm_inter = float(self._ema.value)
            mm_1 = self._sma_hist[-1]
            mm_2 = self._sma_hist[-2]
            tendencia_alta = (
                mm_2 > mm_1
                and mm_short > mm_1
                and close > self._prev_high
                and close > mm_short
                and mm_short > mm_inter
            )
            tendencia_baixa = (
                mm_2 < mm_1
                and mm_short < mm_1
                and close > self._prev_low
                and close < mm_short
                and mm_short < mm_inter
            )
            side = None
            if tendencia_alta and not is_long:
                side = OrderSide.BUY
            elif tendencia_baixa and not is_short:
                side = OrderSide.SELL
            if side is not None:
                self._entry_price = close
                if in_position:
                    # Close the opposite position first; open only once actually flat.
                    self._deferred_entry = (side, close)
                    self.close_all_positions(trade_id, reduce_only=True)
                else:
                    self._enter(side, close)

        if self._sma.initialized:
            self._sma_hist.append(float(self._sma.value))
        self._prev_high = high
        self._prev_low = low
        return ready

    def _exit_hit(
        self,
        high: float,
        low: float,
        close: float,
        *,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        entry = self._entry_price
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        mm_1 = self._sma_hist[-1] if self._sma_hist else 0.0
        if is_short:
            gain_p = entry - entry * tp
            stop_p = entry + entry * sl
            return close < gain_p or close > stop_p or high > mm_1
        if is_long:
            gain_p = entry + entry * tp
            stop_p = entry - entry * sl
            return close > gain_p or close < stop_p or low < mm_1
        return False

    def _restore_entry(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._entry_price = entry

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._sma.reset()
        self._ema.reset()
        self._sma_hist.clear()
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._entry_price = 0.0

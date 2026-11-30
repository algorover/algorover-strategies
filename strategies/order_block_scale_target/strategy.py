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


STRATEGY_SLUG = "order-block-scale-target"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class OrderBlockScaleTargetConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 20
    target1_pct: PositiveFloat = 0.5
    target2_pct: PositiveFloat = 1.0
    target3_pct: PositiveFloat = 1.5
    qty_percent1: PositiveFloat = 50.0
    qty_percent2: PositiveFloat = 30.0
    qty_percent3: PositiveFloat = 20.0
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrderBlockScaleTarget(Strategy):
    """Order-block breakout entries with three-tier percent take-profit scaling.

    FMZ index 3872 (Multi-Level-Institutional-Order-Flow-Quantitative-Strategy-...md).
    Buy block = ``valuewhen`` bearish-then-bullish candle pair with ``highest(high, N)``;
    sell block symmetric with ``lowest(low, N)``. Long when ``close > orderBlockBuy``;
    short when ``close < orderBlockSell``. Scale out 50/30/20% at 0.5/1.0/1.5% targets.
    Session filter is ``true`` in Pine and omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Review 2026-08-17: long/short entries are independent;
    scale-out uses fixed fractions of the entry quantity, not remaining size.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Scale-outs are reduce-only market orders sized from the
    actual open position. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with
    no pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: OrderBlockScaleTargetConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        total = config.qty_percent1 + config.qty_percent2 + config.qty_percent3
        if total > 100.0:
            raise ValueError("exit percentages must not exceed 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback_period)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=2)
        self._order_block_buy = 0.0
        self._order_block_sell = 0.0
        self._tp1_hit = False
        self._tp2_hit = False
        self._tp3_hit = False
        self._entry_qty = 0.0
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

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        exiting = self._exit_pending or stop_hit

        if in_position and not exiting:
            self._manage_scale_targets(long=is_long, high=high, low=low)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

        long_sig, short_sig = self._advance(bar, trade=True)
        if exiting:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_sig and self.config.allow_long and not is_long:
            side, opposite = OrderSide.BUY, is_short
        elif short_sig and self.config.allow_short and not is_short:
            side, opposite = OrderSide.SELL, is_long
        else:
            return
        if opposite:
            # Close the opposite position first; open only once actually flat.
            self._reset_targets()
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)
        self._reset_targets()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)
        self._reset_targets()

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._bars.append((open_, high, low, close))

        if len(self._highs) >= int(self.config.lookback_period) and len(self._bars) >= 2:
            highest = max(self._highs)
            lowest = min(self._lows)
            prev_open, _, _, prev_close = self._bars[-2]
            cur_open, _, _, cur_close = self._bars[-1]
            if prev_close < prev_open and cur_close > cur_open:
                self._order_block_buy = highest
            if prev_close > prev_open and cur_close < cur_open:
                self._order_block_sell = lowest

        long_sig = (
            trade and self._order_block_buy > 0.0 and close > self._order_block_buy
        )
        short_sig = (
            trade and self._order_block_sell > 0.0 and close < self._order_block_sell
        )
        return long_sig, short_sig

    def _manage_scale_targets(self, *, long: bool, high: float, low: float) -> None:
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            return
        t1 = float(self.config.target1_pct) / 100.0
        t2 = float(self.config.target2_pct) / 100.0
        t3 = float(self.config.target3_pct) / 100.0
        if long:
            p1 = entry * (1.0 + t1)
            p2 = entry * (1.0 + t2)
            p3 = entry * (1.0 + t3)
            if not self._tp1_hit and high >= p1:
                self._reduce(long=True, pct=float(self.config.qty_percent1))
                self._tp1_hit = True
            if not self._tp2_hit and high >= p2:
                self._reduce(long=True, pct=float(self.config.qty_percent2))
                self._tp2_hit = True
            if not self._tp3_hit and high >= p3:
                self._reduce(long=True, pct=float(self.config.qty_percent3))
                self._tp3_hit = True
        else:
            p1 = entry * (1.0 - t1)
            p2 = entry * (1.0 - t2)
            p3 = entry * (1.0 - t3)
            if not self._tp1_hit and low <= p1:
                self._reduce(long=False, pct=float(self.config.qty_percent1))
                self._tp1_hit = True
            if not self._tp2_hit and low <= p2:
                self._reduce(long=False, pct=float(self.config.qty_percent2))
                self._tp2_hit = True
            if not self._tp3_hit and low <= p3:
                self._reduce(long=False, pct=float(self.config.qty_percent3))
                self._tp3_hit = True

    def _reduce(self, *, long: bool, pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        assert self.instrument is not None
        pos = positions[0]
        base_qty = self._entry_qty if self._entry_qty > 0.0 else float(pos.quantity)
        reduce_qty = self.instrument.make_qty(
            base_qty * pct / 100.0,
            round_down=True,
        )
        if float(reduce_qty) <= 0:
            return
        side = OrderSide.SELL if long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_targets(self) -> None:
        self._tp1_hit = False
        self._tp2_hit = False
        self._tp3_hit = False
        self._entry_qty = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._entry_qty = float(quantity)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._bars.clear()
        self._order_block_buy = 0.0
        self._order_block_sell = 0.0
        self._reset_targets()

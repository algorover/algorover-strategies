from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class CcZeroCrossWeeklyPivotBatchTpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    cc_length: PositiveInt = 21
    pivot_factor: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 15.0
    take_profit_pct_1: PositiveFloat = 3.0
    take_profit_pct_2: PositiveFloat = 5.0
    take_profit_pct_3: PositiveFloat = 7.0
    take_profit_pct_4: PositiveFloat = 10.0
    qty_pct_1: PositiveFloat = 25.0
    qty_pct_2: PositiveFloat = 25.0
    qty_pct_3: PositiveFloat = 25.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class CcZeroCrossWeeklyPivotBatchTp(Strategy):
    """CC zero-cross long and weekly R3 short with batch percent exits.

    FMZ index 4136 (多级分批止盈BTC机器人交易策略Multi-level-Batch-Take-Profit-BTC-Robot-Trading-Strategy.md).
    Pine long on ``crossover(cc, 0)`` where CC blends RSI and EMA(RSI); short on
    ``crossover(close[1], R3)``; four ``strategy.exit`` legs at 3/5/7/10 percent profit with
    shared 15 percent stop. Weekly pivots use prior week high/low/close. Source ``period: 2h``
    → ``2-HOUR-LAST-EXTERNAL``; weekly pivots on ``1-WEEK-LAST-EXTERNAL``.
    Changelog 2026-08-18: short entry follows ``crossover(close[1], R3)``, not current close.
    """

    def __init__(self, config: CcZeroCrossWeeklyPivotBatchTpConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.weekly_bar_spec}",
        )
        self._rsi = RelativeStrengthIndex(int(config.cc_length), ma_type=MovingAverageType.WILDER)
        self._rsi_ema = ExponentialMovingAverage(int(config.cc_length))
        self._prev_cc: float | None = None
        self._prev_close: float | None = None
        self._prev_prev_close: float | None = None
        self._prev_r3: float = 0.0
        self._weekly_high = 0.0
        self._weekly_low = 0.0
        self._weekly_close = 0.0
        self._r3 = 0.0
        self._entry_price = 0.0
        self._tp_hits = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.weekly_bar_type:
                self._update_weekly_pivot(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._update_weekly_pivot(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._advance_signal(bar, trade=True)

    def _update_weekly_pivot(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._weekly_high = high
        self._weekly_low = low
        self._weekly_close = close
        pp = (high + low + close) / 3.0
        factor = float(self.config.pivot_factor)
        self._r3 = high + factor * (pp - low)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_prev_close = self._prev_prev_close
        prev_r3 = self._prev_r3
        prev_cc = self._prev_cc

        self._rsi.update_raw(close)
        cc = 0.0
        if self._rsi.initialized:
            vrsi = float(self._rsi.value)
            self._rsi_ema.update_raw(vrsi)
            if self._rsi_ema.initialized:
                pp = float(self._rsi_ema.value)
                d = (vrsi - pp) * 5.0
                cc = (vrsi + d + pp) / 2.0

        long_sig = short_sig = False
        if trade and prev_cc is not None and self._rsi_ema.initialized:
            long_sig = _crossed_over(prev_cc, 0.0, cc, 0.0)
            if (
                prev_close is not None
                and prev_prev_close is not None
                and self._r3 > 0.0
                and prev_r3 > 0.0
            ):
                short_sig = _crossed_over(prev_prev_close, prev_r3, prev_close, self._r3)

        self._prev_cc = cc
        self._prev_prev_close = prev_close
        self._prev_r3 = self._r3
        self._prev_close = close

        if not trade:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._manage_batch_exits(high=high, low=low, is_long=is_long)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._has_pending():
            return

        if long_sig and not is_long:
            if is_short:
                self._close_all()
            self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._close_all()
            self._open(OrderSide.SELL, close)

    def _manage_batch_exits(self, *, high: float, low: float, is_long: bool) -> None:
        entry = self._entry_price or self._average_entry()
        if entry is None or entry <= 0.0:
            return
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            if low <= entry * (1.0 - stop_pct):
                self._close_all()
                return
            targets = [
                float(self.config.take_profit_pct_1),
                float(self.config.take_profit_pct_2),
                float(self.config.take_profit_pct_3),
                float(self.config.take_profit_pct_4),
            ]
            qty_pcts = [
                float(self.config.qty_pct_1),
                float(self.config.qty_pct_2),
                float(self.config.qty_pct_3),
                100.0,
            ]
            for idx in range(self._tp_hits, 4):
                target = entry * (1.0 + targets[idx] / 100.0)
                if high >= target:
                    self._partial_close(qty_pcts[idx])
                    self._tp_hits = idx + 1
                    if not self.portfolio.is_net_long(self.config.instrument_id):
                        self._reset_position_state()
                    return
        else:
            if high >= entry * (1.0 + stop_pct):
                self._close_all()
                return
            targets = [
                float(self.config.take_profit_pct_1),
                float(self.config.take_profit_pct_2),
                float(self.config.take_profit_pct_3),
                float(self.config.take_profit_pct_4),
            ]
            qty_pcts = [
                float(self.config.qty_pct_1),
                float(self.config.qty_pct_2),
                float(self.config.qty_pct_3),
                100.0,
            ]
            for idx in range(self._tp_hits, 4):
                target = entry * (1.0 - targets[idx] / 100.0)
                if low <= target:
                    self._partial_close(qty_pcts[idx])
                    self._tp_hits = idx + 1
                    if not self.portfolio.is_net_short(self.config.instrument_id):
                        self._reset_position_state()
                    return

    def _partial_close(self, qty_pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        raw_qty = float(position.quantity) * qty_pct / 100.0
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        if quantity is None or quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if position.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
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

    def _open(self, side: OrderSide, price: float) -> None:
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
        self._entry_price = price
        self._tp_hits = 0

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_position_state()

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._tp_hits = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="cc-zero-cross-weekly-pivot-batch-tp", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cc-zero-cross-weekly-pivot-batch-tp", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_ema.reset()
        self._prev_cc = None
        self._prev_close = None
        self._prev_prev_close = None
        self._prev_r3 = 0.0
        self._weekly_high = 0.0
        self._weekly_low = 0.0
        self._weekly_close = 0.0
        self._r3 = 0.0
        self._reset_position_state()

        return True

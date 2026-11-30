from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "probability-enhanced-rsi-long"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class ProbabilityEnhancedRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveInt = 35
    rsi_overbought: PositiveInt = 75
    lookback_period: PositiveInt = 30
    min_win_probability: float = 51.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ProbabilityEnhancedRsiLong(Strategy):
    """RSI oversold long with rolling virtual-trade win-rate gate and brackets.

    FMZ index 3477 (Probability-Enhanced-RSI-Strategy.md). Long when RSI crosses under
    oversold (35) and recent virtual long win rate ≥ 51%; exit on RSI cross above 75
    or percent TP/SL brackets. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Probability replay matches Pine ``Probabilities(look)`` loop semantics.
    Review 2026-08-14: fixed ``valuewhen``-indexed ``p[i]`` / ``p2[i]`` replay.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source percent stop/target are fixed at entry; every
    exit cancels open orders and closes reduce-only through a persistent latch until flat
    with nothing pending. After a restart an open position without recorded brackets
    rebuilds them from the position ``avg_px_open``; a net position without a strategy
    position record is latch-closed. The Nautilus RSI value is on a 0-1 scale while the
    thresholds are 0-100, so the default signals never trigger (kept unchanged).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    """

    def __init__(self, config: ProbabilityEnhancedRsiLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._prev_rsi: float | None = None
        self._history: deque[dict[str, float | bool]] = deque(
            maxlen=int(config.lookback_period) + 5,
        )
        self._entry_price: float | None = None
        self._take_profit: float | None = None
        self._stop_loss: float | None = None
        self._exit_pending = False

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
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)

        exit_now = self._exit_pending
        if in_position and not exit_now:
            if not is_long or not self._restore_brackets():
                exit_now = True
            elif state["exit_signal"]:
                exit_now = True
            elif self._stop_loss is not None and low <= self._stop_loss:
                exit_now = True
            elif self._take_profit is not None and high >= self._take_profit:
                exit_now = True
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = False

        if (
            state["trigger"]
            and not is_long
            and state["probability"] >= float(self.config.min_win_probability)
            and not self._has_pending()
        ):
            self._enter(OrderSide.BUY, close)

    def _restore_brackets(self) -> bool:
        """Rebuild missing brackets from the actual average entry; False when impossible."""
        if self._stop_loss is not None and self._take_profit is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return False
        self._set_brackets(avg)
        return True

    def _set_brackets(self, entry: float) -> None:
        self._entry_price = entry
        self._take_profit = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        self._stop_loss = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_brackets(self) -> None:
        self._entry_price = None
        self._take_profit = None
        self._stop_loss = None

    def _probability(self) -> float:
        lookback = int(self.config.lookback_period)
        if lookback <= 0 or len(self._history) < 2:
            return 0.0

        rows = list(self._history)
        is_active_long = False
        is_sell_long = False
        long_flags: list[bool] = []
        close_tp_flags: list[bool] = []

        for index, row in enumerate(rows):
            trigger = bool(row["trigger"])
            exit_signal = bool(row["exit_signal"])
            long_cond = (not is_active_long) and trigger
            close_tp = (not is_sell_long) and exit_signal
            long_flags.append(long_cond)
            close_tp_flags.append(close_tp)

            next_active_long = is_active_long
            next_sell_long = is_sell_long
            for offset in range(1, lookback + 1):
                hist_idx = index - offset
                if hist_idx < 0:
                    continue
                if long_flags[hist_idx]:
                    next_active_long = True
                    next_sell_long = False
                if close_tp_flags[hist_idx]:
                    next_active_long = False
                    next_sell_long = True
            is_active_long = next_active_long
            is_sell_long = next_sell_long

        last_entry = math.nan
        last_exit = math.nan
        entry_prices: list[float] = []
        exit_prices: list[float] = []
        for index, row in enumerate(rows):
            if long_flags[index]:
                last_entry = float(row["close"])
            if close_tp_flags[index]:
                last_exit = float(row["close"])
            entry_prices.append(last_entry)
            exit_prices.append(last_exit)

        positive = 0
        negative = 0
        last_index = len(rows) - 1
        for offset in range(1, lookback + 1):
            hist_idx = last_index - offset
            if hist_idx < 0:
                break
            entry_px = entry_prices[hist_idx]
            exit_px = exit_prices[hist_idx]
            if not math.isnan(entry_px) and not math.isnan(exit_px) and entry_px > exit_px:
                positive += 1
            else:
                negative -= 1
        return (positive / lookback) * 100.0

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rsi = float(self._rsi.value)
        trigger = False
        exit_signal = False
        if self._prev_rsi is not None:
            trigger = _crossed_under(self._prev_rsi, float(self.config.rsi_oversold), rsi, float(self.config.rsi_oversold))
            exit_signal = _crossed_over(
                self._prev_rsi,
                float(self.config.rsi_overbought),
                rsi,
                float(self.config.rsi_overbought),
            )
        self._prev_rsi = rsi
        self._history.append(
            {
                "close": close,
                "trigger": trigger,
                "exit_signal": exit_signal,
            },
        )
        if not trade:
            return None
        return {
            "trigger": trigger,
            "exit_signal": exit_signal,
            "probability": self._probability(),
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(price)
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
        self._rsi.reset()
        self._prev_rsi = None
        self._history.clear()
        self._exit_pending = False
        self._clear_brackets()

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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "elliott-td-wave-bracket"


class ElliottTdWaveBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    td_length: PositiveInt = 9
    wave_ema_length: PositiveInt = 21
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ElliottTdWaveBracket(Strategy):
    """Elliott wave pivots with triple TD Sequential confirmation and wave brackets.

    FMZ index 3601 — 基于艾略特波浪与汤姆德马克顺势交易策略-Elliott-Wave-and-Tom-DeMark-Trend-Following-Trading-Strategy.md.
    Long when ``tdUpCount == td_length * 3`` with wave5 set; short on symmetric down count.
    Brackets use wave1/wave3 for longs and wave4/wave2 for shorts. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. Review 2026-08-17: Pine ``strategy.exit`` series (wave3/wave1,
    wave2/wave4) refresh every bar and fill against the prior bar's levels; bracket hits
    process before the pending-order gate.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite entry closes reduce-only first
    and opens in ``on_position_closed`` only when flat with no pending orders.
    Bracket hits cancel open orders and close reduce-only through a persistent
    latch until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip and exit latch.
    """

    def __init__(self, config: ElliottTdWaveBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=8)
        self._ema: float | None = None
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._wave_trend = 0
        self._wave1: float | None = None
        self._wave2: float | None = None
        self._wave3: float | None = None
        self._wave4: float | None = None
        self._wave5: float | None = None
        self._td_up = 0
        self._td_down = 0
        self._take_profit_price: float | None = None
        self._stop_price: float | None = None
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
        prev_wave1 = self._wave1
        prev_wave2 = self._wave2
        prev_wave3 = self._wave3
        prev_wave4 = self._wave4
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        enter_long, enter_short, _, _ = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if is_long and prev_wave1 is not None and prev_wave3 is not None:
            self._take_profit_price = prev_wave3
            self._stop_price = prev_wave1
            if high >= self._take_profit_price or low <= self._stop_price:
                self._take_profit_price = None
                self._stop_price = None
                self._latch_exit(True)
                return
        elif is_short and prev_wave2 is not None and prev_wave4 is not None:
            self._take_profit_price = prev_wave2
            self._stop_price = prev_wave4
            if low <= self._take_profit_price or high >= self._stop_price:
                self._take_profit_price = None
                self._stop_price = None
                self._latch_exit(True)
                return
        if self._has_pending():
            return
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        self._closes.append(close)
        if len(self._closes) < 5:
            self._prev_close = close
            return None

        close_4 = self._closes[-5]
        if close > close_4:
            self._td_up += 1
            self._td_down = 0
        elif close < close_4:
            self._td_down += 1
            self._td_up = 0
        else:
            self._td_up = 0
            self._td_down = 0

        self._prev_ema = self._ema
        self._ema = ema_next(self._ema, close, int(self.config.wave_ema_length))
        if self._prev_ema is None or prev_close is None:
            self._prev_close = close
            return None

        if crossed_over(prev_close, self._prev_ema, close, self._ema):
            self._wave_trend = 1
        elif crossed_under(prev_close, self._prev_ema, close, self._ema):
            self._wave_trend = -1
        if self._wave_trend == 1:
            self._wave1 = close
            self._wave3 = close
            self._wave5 = close
        elif self._wave_trend == -1:
            self._wave2 = close
            self._wave4 = close

        td_target = int(self.config.td_length) * 3
        ready = self._wave5 is not None
        enter_long = ready and self._td_up == td_target
        enter_short = ready and self._td_down == td_target
        self._prev_close = close
        if not trade:
            return (False, False, False, False)
        return enter_long, enter_short, False, False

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

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "rma-quad-stack-atr-bracket"


class _WilderRma:
    """Pine ``ta.rma``: SMA seed then Wilder smooth."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class RmaQuadStackAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1_length: PositiveInt = 5
    ma2_length: PositiveInt = 10
    ma3_length: PositiveInt = 15
    ma4_length: PositiveInt = 25
    atr_length: PositiveInt = 14
    atr_sma_length: PositiveInt = 40
    atr_filter_on: bool = True
    sl_atr_multiplier: PositiveFloat = 3.0
    tp_rr_ratio: PositiveFloat = 1.8
    tp_quantity_pct: PositiveFloat = 50.0
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class RmaQuadStackAtrBracket(Strategy):
    """Four RMA stack trend entries with ATR filter and R:R brackets.

    FMZ index 3560 (Trend-Following-Strategy-Based-on-Moving-Average.md). Long when
    RMA(5)≥RMA(10)≥RMA(15)≥RMA(25) and optional ATR≥SMA(ATR); short on inverse stack.
    Close when stack alignment breaks. ATR stop ratchets from entry; partial take-profit
    at R:R target (50% qty). Source ``period: 1d``. Managed ``order_fraction`` sizing.

    Changelog:
    - 2026-08-17: ATR uses Wilder/RMA to match Pine ``ta.atr`` (not Nautilus SMA default).
    - Strategy Refactor V3: every opening order goes through the shared managed capital-
      fraction decision with the Runtime exposure snapshot (replacing the account-balance
      ``notional_fraction``). An entry against an open position closes reduce-only first
      and opens only in ``on_position_closed`` once flat with nothing pending. An ATR stop
      hit cancels open orders and latches reduce-only closes until actually flat with
      nothing pending (no entry on that path). After a restart the ATR stop is rebuilt from
      the actual average entry and the current ATR; a net position without a strategy
      position record is closed. The partial take-profit stays reduce-only.
    """

    def __init__(self, config: RmaQuadStackAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.sl_atr_multiplier < 0.1:
            raise ValueError("sl_atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma1 = _WilderRma(int(config.ma1_length))
        self._ma2 = _WilderRma(int(config.ma2_length))
        self._ma3 = _WilderRma(int(config.ma3_length))
        self._ma4 = _WilderRma(int(config.ma4_length))
        self._atr = AverageTrueRange(
            int(config.atr_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._atr_values: deque[float] = deque(maxlen=int(config.atr_sma_length))
        self._prev_stack_long = False
        self._prev_stack_short = False
        self._entry_atr = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._partial_taken = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        stack = self._update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if stack is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        risk_hit = False
        if in_position and not self._exit_pending:
            if self._ensure_stop(long=is_long, atr=float(stack["atr"])):
                self._refresh_stop(close=close, high=high, low=low, long=is_long)
                risk_hit = self._stop_hit(long=is_long, high=high, low=low)
            else:
                risk_hit = True
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                self._prev_stack_long = stack["stack_long"]
                self._prev_stack_short = stack["stack_short"]
                return
            is_long = is_short = False
        elif in_position:
            self._take_partial(long=is_long, high=high, low=low)

        close_long = self.config.allow_long and self._prev_stack_long and not stack["stack_long"]
        close_short = self.config.allow_short and self._prev_stack_short and not stack["stack_short"]
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False

        enter_long = stack["open_long"] and self.config.allow_long and not is_long
        enter_short = stack["open_short"] and self.config.allow_short and not is_short
        if enter_long or enter_short:
            self._entry_atr = stack["atr"]

        self._prev_stack_long = stack["stack_long"]
        self._prev_stack_short = stack["stack_short"]

        if self._has_pending():
            return

        if enter_long:
            if is_short:
                self._flip(OrderSide.BUY, close, self._entry_atr)
            else:
                self._open(OrderSide.BUY, close, self._entry_atr)
        elif enter_short:
            if is_long:
                self._flip(OrderSide.SELL, close, self._entry_atr)
            else:
                self._open(OrderSide.SELL, close, self._entry_atr)

    def _open(self, side: OrderSide, price: float, atr: float) -> None:
        self._enter(side, price)
        self._entry_atr = atr
        self._set_brackets(long=side == OrderSide.BUY, entry=price, atr=atr)

    def _flip(self, side: OrderSide, price: float, atr: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, price, atr)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr)

    def _ensure_stop(self, *, long: bool, atr: float) -> bool:
        """Rebuild a missing ATR stop from the actual average entry (e.g. after a restart)."""
        if self._stop_price > 0.0:
            return True
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            return False
        atr = self._entry_atr if self._entry_atr > 0.0 else atr
        if atr <= 0.0:
            return False
        self._entry_atr = atr
        self._set_brackets(long=long, entry=entry, atr=atr)
        return self._stop_price > 0.0

    def _update(self, bar: Bar) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        self._ma1.update(close)
        self._ma2.update(close)
        self._ma3.update(close)
        self._ma4.update(close)
        self._atr.handle_bar(bar)
        if self._atr.initialized:
            self._atr_values.append(float(self._atr.value))

        if not all(
            ma.initialized for ma in (self._ma1, self._ma2, self._ma3, self._ma4)
        ):
            return None
        if self.config.atr_filter_on and len(self._atr_values) < self._atr_values.maxlen:
            return None

        ma1, ma2, ma3, ma4 = (
            self._ma1.value,
            self._ma2.value,
            self._ma3.value,
            self._ma4.value,
        )
        stack_long = ma1 >= ma2 >= ma3 >= ma4
        stack_short = ma1 <= ma2 <= ma3 <= ma4
        atr_ok = True
        if self.config.atr_filter_on and self._atr.initialized:
            atr_val = float(self._atr.value)
            atr_sma = sum(self._atr_values) / len(self._atr_values)
            atr_ok = atr_val >= atr_sma

        open_long = stack_long and (not self.config.atr_filter_on or atr_ok)
        open_short = stack_short and (not self.config.atr_filter_on or atr_ok)
        return {
            "stack_long": stack_long,
            "stack_short": stack_short,
            "open_long": open_long,
            "open_short": open_short,
            "atr": float(self._atr.value) if self._atr.initialized else 0.0,
        }

    def _set_brackets(self, *, long: bool, entry: float, atr: float) -> None:
        mult = float(self.config.sl_atr_multiplier)
        rr = float(self.config.tp_rr_ratio)
        self._partial_taken = False
        if long:
            stop = entry - mult * atr
            self._stop_price = stop
            self._take_profit_price = entry + rr * (entry - stop)
        else:
            stop = entry + mult * atr
            self._stop_price = stop
            self._take_profit_price = entry - rr * (stop - entry)

    def _refresh_stop(self, *, close: float, high: float, low: float, long: bool) -> None:
        if self._entry_atr <= 0:
            return
        mult = float(self.config.sl_atr_multiplier)
        avg = self._average_entry()
        ref = avg if avg is not None else close
        if long:
            candidate = ref - mult * self._entry_atr
            self._stop_price = max(candidate, self._stop_price)
        else:
            candidate = ref + mult * self._entry_atr
            self._stop_price = min(candidate, self._stop_price) if self._stop_price > 0 else candidate

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0:
            return False
        return low <= self._stop_price if long else high >= self._stop_price

    def _take_partial(self, *, long: bool, high: float, low: float) -> None:
        """Source partial take-profit at the R:R target; reduce-only from the actual position."""
        if self._stop_price <= 0 or self._partial_taken:
            return
        hit_tp = high >= self._take_profit_price if long else low <= self._take_profit_price
        if not hit_tp:
            return
        self._partial_taken = True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        assert self.instrument is not None
        reduce_qty = self.instrument.make_qty(
            float(pos.quantity) * float(self.config.tp_quantity_pct) / 100.0,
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

    def _clear_brackets(self) -> None:
        self._entry_atr = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._partial_taken = False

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ma in (self._ma1, self._ma2, self._ma3, self._ma4):
            ma.reset()
        self._atr.reset()
        self._atr_values.clear()
        self._prev_stack_long = False
        self._prev_stack_short = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

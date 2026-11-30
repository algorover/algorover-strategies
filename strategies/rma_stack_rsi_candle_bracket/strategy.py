from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


STRATEGY_SLUG = "rma-stack-rsi-candle-bracket"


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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RmaStackRsiCandleBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 9
    mid_len: PositiveInt = 21
    slow_len: PositiveInt = 50
    rsi_len: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 0.5
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class RmaStackRsiCandleBracket(Strategy):
    """Three-RMA stack with RSI and candle-break entries plus slow-RMA take-profit.

    FMZ index 3869 (Multi-Layer-Dynamic-Threshold-RMA-Trading-Strategy-...md).
    Long when fast>mid>slow RMA stack, ``crossover(close, midRMA)``, RSI>50, and
    ``close > high[1]``; short on inverse stack, ``crossunder(close, midRMA)``, RSI<50,
    and ``close < low[1]``. ``strategy.exit`` limit at slow RMA; stop converted from
    Pine ``slPoints * mintick`` to ``stop_loss_pct`` for crypto perps. Weekly threshold
    and market-type inputs are plot-only in Pine and omitted. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. A bracket hit
    cancels open orders and latches reduce-only closes until actually flat with nothing
    pending (no entry on that path). After a restart the stop is rebuilt from the actual
    average entry and the take-profit from the current slow RMA; a net position without a
    strategy position record is closed. The ported RSI is Nautilus' 0-1 scale compared
    with the 50 threshold; that signal logic is unchanged.
    """

    def __init__(self, config: RmaStackRsiCandleBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _WilderRma(int(config.fast_len))
        self._mid = _WilderRma(int(config.mid_len))
        self._slow = _WilderRma(int(config.slow_len))
        self._rsi = RelativeStrengthIndex(int(config.rsi_len), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_mid: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Brackets are checked against the levels armed before this bar's indicator update.
        risk_hit = in_position and (
            not self._ensure_brackets(long=is_long)
            or self._bracket_hit(long=is_long, high=high, low=low)
        )

        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return

        long_sig, short_sig, slow_rma = signals
        if long_sig and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, slow_rma)
            else:
                self._open(OrderSide.BUY, close, slow_rma)
        elif short_sig and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, slow_rma)
            else:
                self._open(OrderSide.SELL, close, slow_rma)

    def _open(self, side: OrderSide, price: float, slow_rma: float) -> None:
        self._enter(side, price)
        self._arm_stop(price, long=side == OrderSide.BUY)
        self._take_profit_price = slow_rma

    def _arm_stop(self, entry: float, *, long: bool) -> None:
        pct = float(self.config.stop_loss_pct) / 100.0
        self._stop_price = entry * (1.0 - pct) if long else entry * (1.0 + pct)

    def _flip(self, side: OrderSide, price: float, slow_rma: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, price, slow_rma)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, slow_rma = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, slow_rma)

    def _ensure_brackets(self, *, long: bool) -> bool:
        """Rebuild a missing stop from the actual average entry (e.g. after a restart)."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_stop(entry, long=long)
        if self._take_profit_price <= 0.0 and self._slow.initialized:
            self._take_profit_price = float(self._slow.value)
        return True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_mid = self._prev_mid
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._fast.update(close)
        self._mid.update(close)
        self._slow.update(close)
        self._rsi.update_raw(close)

        long_sig = short_sig = False
        slow_rma = self._slow.value
        if (
            trade
            and self._fast.initialized
            and self._mid.initialized
            and self._slow.initialized
            and self._rsi.initialized
            and prev_close is not None
            and prev_mid is not None
            and prev_high is not None
            and prev_low is not None
        ):
            fast_val = self._fast.value
            mid_val = self._mid.value
            slow_val = self._slow.value
            rsi_val = float(self._rsi.value)
            bullish = fast_val > mid_val > slow_val
            bearish = fast_val < mid_val < slow_val
            long_sig = (
                bullish
                and crossed_over(prev_close, prev_mid, close, mid_val)
                and rsi_val > 50.0
                and close > prev_high
            )
            short_sig = (
                bearish
                and crossed_under(prev_close, prev_mid, close, mid_val)
                and rsi_val < 50.0
                and close < prev_low
            )
            slow_rma = slow_val

        if self._mid.initialized:
            self._prev_mid = self._mid.value
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low

        if not all(
            m.initialized for m in (self._fast, self._mid, self._slow)
        ) or not self._rsi.initialized:
            return None
        return long_sig, short_sig, slow_rma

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
        for ma in (self._fast, self._mid, self._slow):
            ma.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._prev_mid = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

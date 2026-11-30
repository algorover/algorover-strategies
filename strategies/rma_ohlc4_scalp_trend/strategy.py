from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import HullMovingAverage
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


STRATEGY_SLUG = "rma-ohlc4-scalp-trend"


class _WilderRma:
    """Pine ``ta.rma``: SMA seed then Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self._length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update_raw(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class RmaOhlc4ScalpTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rma_length: PositiveInt = 6
    trend_hma_length: PositiveInt = 200
    take_profit_ticks: PositiveInt = 4500
    stop_loss_ticks: PositiveInt = 2500
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class RmaOhlc4ScalpTrend(Strategy):
    """RMA vs OHLC4 cross scalp with HMA/SMA trend filter and tick brackets.

    FMZ index 3161 (Scalping-Trading-Strategy-Based-on-Double-Moving-Average.md).
    Executable Pine: ``request.security(..., '60', ...)`` drives signals — RMA(6) vs
    chart ``ohlc4`` cross with HMA(200)/SMA(12) slope filter; ``strategy.exit`` uses
    fixed tick profit/loss. Chart ``period: 3m`` with 60m security → signal bars on
    ``1-HOUR-LAST-EXTERNAL``; trend filter computed on the same 1h bars (Pine used 3m
    chart slopes). Volume scanner plots omitted.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A cross against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. A tick-bracket hit
    cancels open orders and latches reduce-only closes until actually flat with nothing
    pending (no entry on that path). After a restart the tick brackets are rebuilt from the
    actual average entry; a net position without a strategy position record is closed.
    """

    def __init__(self, config: RmaOhlc4ScalpTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rma = _WilderRma(int(config.rma_length))
        self._trend_hma = HullMovingAverage(int(config.trend_hma_length))
        self._prev_rma: float | None = None
        self._prev_ohlc4: float | None = None
        self._prev_hma: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            not self._ensure_brackets(long=is_long)
            or self._bracket_hit(high, low, long=is_long)
        )
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return

        long_sig, short_sig = signals
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _bracket_hit(self, high: float, low: float, *, long: bool) -> bool:
        if long:
            return (self._take_profit_price > 0.0 and high >= self._take_profit_price) or (
                self._stop_price > 0.0 and low <= self._stop_price)
        return (self._take_profit_price > 0.0 and low <= self._take_profit_price) or (
            self._stop_price > 0.0 and high >= self._stop_price)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _ensure_brackets(self, *, long: bool) -> bool:
        """Rebuild missing tick brackets from the actual average entry (e.g. after a restart)."""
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
        self._arm_brackets(entry, long=long)
        return self._stop_price > 0.0

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        close = bar.close.as_double()
        prev_rma = self._prev_rma
        prev_ohlc4 = self._prev_ohlc4
        prev_hma = self._prev_hma

        self._rma.update_raw(close)
        self._trend_hma.update_raw(close)

        if not (
            self._rma.initialized
            and self._trend_hma.initialized
            and prev_rma is not None
            and prev_ohlc4 is not None
            and prev_hma is not None
        ):
            if self._rma.initialized:
                self._prev_rma = float(self._rma.value)
            self._prev_ohlc4 = ohlc4
            if self._trend_hma.initialized:
                self._prev_hma = float(self._trend_hma.value)
            return None

        rma_val = float(self._rma.value)
        hma_val = float(self._trend_hma.value)

        c_up = ohlc4 > rma_val and prev_ohlc4 <= prev_rma
        c_dn = rma_val > ohlc4 and prev_rma <= prev_ohlc4
        hma_rising = hma_val > prev_hma
        hma_falling = hma_val < prev_hma

        long_sig = c_up and hma_rising
        short_sig = c_dn and hma_falling

        self._prev_rma = rma_val
        self._prev_ohlc4 = ohlc4
        self._prev_hma = hma_val
        return long_sig, short_sig

    def _tick_size(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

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
        self._arm_brackets(price, long=side == OrderSide.BUY)

    def _arm_brackets(self, price: float, *, long: bool) -> None:
        tick = self._tick_size()
        tp_dist = float(self.config.take_profit_ticks) * tick
        sl_dist = float(self.config.stop_loss_ticks) * tick
        self._entry_price = price
        if long:
            self._take_profit_price = price + tp_dist
            self._stop_price = price - sl_dist
        else:
            self._take_profit_price = price - tp_dist
            self._stop_price = price + sl_dist

    def _clear_brackets(self) -> None:
        self._entry_price = self._stop_price = self._take_profit_price = 0.0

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
        self._rma.reset()
        self._trend_hma.reset()
        self._prev_rma = None
        self._prev_ohlc4 = None
        self._prev_hma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

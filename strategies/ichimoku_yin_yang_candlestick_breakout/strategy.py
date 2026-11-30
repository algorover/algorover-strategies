from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ichimoku-yin-yang-candlestick-breakout"


class _RangeMidpoint:
    """Maintain the midpoint of the rolling highest high and lowest low."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class IchimokuYinYangCandlestickBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    chikou_offset: PositiveInt = 26
    cloud_displacement: PositiveInt = 26
    take_profit_cash: PositiveFloat = 100.0
    stop_loss_cash: PositiveFloat = 100.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 500.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class IchimokuYinYangCandlestickBreakout(Strategy):
    """Trade close-price breakouts of the displaced Ichimoku cloud.

    The source uses daily bars, evaluates entries at the bar close, and applies
    fixed quote-currency profit and loss distances to the active position.
    Chikou offset is retained as a source parameter but does not affect signals.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` 1.0 at leverage 1 replaces full-equity
    sizing). A reversal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders; it
    no longer adds the close quantity onto one netting order. The cash levels are rebuilt
    every bar from the actual position quantity and average entry (``avg_px_open``), so
    they survive a restart. A stop breach, or a net position without a strategy position
    record, cancels open orders and latches reduce-only closes until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg-fill cash levels and exit latch.
    """

    def __init__(self, config: IchimokuYinYangCandlestickBreakoutConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_cash < 1.0:
            raise ValueError("stop_loss_cash must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _RangeMidpoint(int(config.tenkan_period))
        self._kijun = _RangeMidpoint(int(config.kijun_period))
        self._senkou_b = _RangeMidpoint(int(config.senkou_b_period))
        self._span_a_history: deque[float] = deque(maxlen=int(config.cloud_displacement))
        self._span_b_history: deque[float] = deque(maxlen=int(config.cloud_displacement))
        self._previous_close: float | None = None
        self._previous_cloud_top: float | None = None
        self._previous_cloud_bottom: float | None = None
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_kind = self._cash_exit_kind(bar, is_long=is_long) if in_position else None
        if self._exit_pending or exit_kind == "STOP":
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif exit_kind == "TAKE_PROFIT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_cash_exit()
            return
        if signal is None or self._has_pending_orders():
            return

        cross_up, cross_down = signal
        close = bar.close.as_double()
        side: OrderSide | None = None
        if cross_up and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif cross_down and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_cash_exit()
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _cash_exit_kind(self, bar: Bar, *, is_long: bool) -> str | None:
        """Return STOP/TAKE_PROFIT from cash levels rebuilt from the actual position."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return "STOP"
        position = positions[0]
        entry = float(position.avg_px_open)
        quantity = abs(float(position.quantity))
        if entry <= 0.0 or quantity <= 0.0:
            return "STOP"
        self._set_cash_exit(OrderSide.BUY if is_long else OrderSide.SELL, entry, quantity)
        if self._take_profit_price == 0.0 and self._stop_loss_price == 0.0:
            return "STOP"
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            if low <= self._stop_loss_price:
                return "STOP"
            return "TAKE_PROFIT" if high >= self._take_profit_price else None
        if high >= self._stop_loss_price:
            return "STOP"
        return "TAKE_PROFIT" if low <= self._take_profit_price else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        return self._advance_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(self, high: float, low: float, close: float) -> tuple[bool, bool] | None:
        """Advance indicator state and return ``(cross_up, cross_down)`` when ready."""
        previous_close = self._previous_close
        previous_top = self._previous_cloud_top
        previous_bottom = self._previous_cloud_bottom
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        self._previous_close = close
        if self._tenkan.value is None or self._kijun.value is None or self._senkou_b.value is None:
            return None

        self._span_a_history.append((self._tenkan.value + self._kijun.value) / 2.0)
        self._span_b_history.append(self._senkou_b.value)
        if len(self._span_a_history) < self._span_a_history.maxlen:
            return None

        cloud_top = max(self._span_a_history[0], self._span_b_history[0])
        cloud_bottom = min(self._span_a_history[0], self._span_b_history[0])
        cross_up = (
            previous_close is not None
            and previous_top is not None
            and previous_close <= previous_top
            and close > cloud_top
        )
        cross_down = (
            previous_close is not None
            and previous_bottom is not None
            and previous_close >= previous_bottom
            and close < cloud_bottom
        )
        self._previous_cloud_top = cloud_top
        self._previous_cloud_bottom = cloud_bottom
        return cross_up, cross_down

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

    def _set_cash_exit(self, side: OrderSide, entry_price: float, quantity: float) -> None:
        assert self.instrument is not None
        point_value = quantity * float(self.instrument.multiplier)
        if point_value <= 0.0:
            self._clear_cash_exit()
            return
        profit_distance = float(self.config.take_profit_cash) / point_value
        loss_distance = float(self.config.stop_loss_cash) / point_value
        if side == OrderSide.BUY:
            self._take_profit_price = entry_price + profit_distance
            self._stop_loss_price = entry_price - loss_distance
        else:
            self._take_profit_price = entry_price - profit_distance
            self._stop_loss_price = entry_price + loss_distance

    def _clear_cash_exit(self) -> None:
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._span_a_history.clear()
        self._span_b_history.clear()
        self._previous_close = None
        self._previous_cloud_top = None
        self._previous_cloud_bottom = None
        self._clear_cash_exit()
        self._exit_pending = False
        self._deferred_entry = None

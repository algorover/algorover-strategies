from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-close-cross-pct-bracket-flip"


class SmaCloseCrossPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 20
    target_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCloseCrossPctBracketFlip(Strategy):
    """Close versus SMA edge entries with percent bracket and flip.

    FMZ index 5040 (MA-Cross-Strategy.md). ``exrem`` edge on close crossing SMA(20):
    long when close crosses above the average, short when crossing below. While flat,
    enter on the edge; while positioned, opposite edge flips; otherwise bracket TP/SL
    from avg price plus/minus close-scaled percentages per Pine. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``. Dhan alert JSON omitted.

    Changelog 2026-08-20: bracket refresh uses close vs SMA stance (Pine pre-exrem),
    not a fixed short-side offset while holding long.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source avg-price bracket is kept: the stop leg is the loss exit and latches
    (cancel orders, keep closing reduce-only) until flat with nothing pending; the target
    leg closes reduce-only. Levels are rebuilt from the actual average fill
    (``avg_px_open``) with the last completed bar's close/SMA stance whenever no level is
    recorded (first bar after a fill, or after a restart); a position without a strategy
    record is closed through the latch. A flip closes first and opens the new side only
    after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: SmaCloseCrossPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        stop_hit = target_hit = False
        if in_position:
            if self._fill_price() is None:
                # Net position without a strategy position record: exit, never hold unprotected.
                stop_hit = True
            else:
                if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                    self._rebuild_brackets(close, is_long=is_long)
                if is_long:
                    stop_hit = low <= self._stop_price
                    target_hit = high >= self._take_profit_price
                else:
                    stop_hit = high >= self._stop_price
                    target_hit = low <= self._take_profit_price

        long_edge, short_edge = self._advance(close, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            self._clear_brackets()
            is_long = is_short = False
        elif target_hit:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            # Re-read: a synchronous fill leaves the account flat; otherwise the close is pending.
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        if self._has_pending():
            return
        if not self._ma.initialized:
            return

        ma_val = float(self._ma.value)

        if is_long and short_edge:
            self._clear_brackets()
            self._stage(OrderSide.SELL, close, opposite_open=True)
        elif is_short and long_edge:
            self._clear_brackets()
            self._stage(OrderSide.BUY, close, opposite_open=True)
        elif not is_long and not is_short:
            if long_edge:
                self._stage(OrderSide.BUY, close, opposite_open=False)
            elif short_edge:
                self._stage(OrderSide.SELL, close, opposite_open=False)
        elif (is_long and not short_edge) or (is_short and not long_edge):
            self._refresh_brackets(close=close, ma_val=ma_val)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        prev_close = self._prev_close
        prev_ma = self._prev_ma
        self._ma.update_raw(close)
        long_edge = short_edge = False
        if trade and self._ma.initialized and prev_close is not None and prev_ma is not None:
            ma_val = float(self._ma.value)
            long_edge = prev_close < prev_ma and close >= ma_val
            short_edge = prev_close >= prev_ma and close < ma_val
        if self._ma.initialized:
            self._prev_ma = float(self._ma.value)
        self._prev_close = close
        return long_edge, short_edge

    def _refresh_brackets(self, *, close: float, ma_val: float) -> None:
        avg_px = self._fill_price()
        if avg_px is None:
            self._clear_brackets()
            return
        target_frac = float(self.config.target_pct) / 100.0
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        if close >= ma_val:
            self._take_profit_price = avg_px + close * target_frac
            self._stop_price = avg_px - close * stop_frac
        else:
            self._take_profit_price = avg_px - close * target_frac
            self._stop_price = avg_px + close * stop_frac

    def _rebuild_brackets(self, close: float, *, is_long: bool) -> None:
        """Source refresh with the last completed bar's close and SMA stance.

        The source refreshes at the end of the entry bar; when no level is recorded
        (fresh fill or restart) the previous close/SMA reproduce that refresh.
        """
        ref_close = self._prev_close if self._prev_close is not None else close
        if self._prev_ma is not None:
            self._refresh_brackets(close=ref_close, ma_val=self._prev_ma)
        else:
            self._refresh_brackets(close=ref_close, ma_val=ref_close if is_long else float("inf"))

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self._clear_brackets()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        self._ma.reset()
        self._prev_close = None
        self._prev_ma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

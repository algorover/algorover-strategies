from __future__ import annotations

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


STRATEGY_SLUG = "renko-atr-trend-reversal"

class PineAtr:
    """Calculate TradingView ATR using an SMA seed followed by Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.previous_close: float | None = None
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close

        if self.value is None:
            self.seed.append(true_range)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + true_range) / self.length
        return self.value


def renko_step(
    *,
    bar_open: float,
    bar_close: float,
    atr: float,
    previous_open_source: float,
    previous_renko_open: float,
    previous_renko_close: float,
) -> tuple[float, float, float, bool, bool]:
    """Advance the two Pine recursive series and return their crossing edges."""

    if bar_open > previous_open_source + atr:
        open_source = previous_open_source + atr
    elif bar_open < previous_open_source - atr:
        open_source = previous_open_source - atr
    else:
        open_source = previous_open_source

    renko_open = previous_open_source if open_source != previous_open_source else previous_renko_open

    if bar_close > previous_renko_close + atr:
        renko_close = previous_renko_close + atr
    elif bar_close < previous_renko_close - atr:
        renko_close = previous_renko_close - atr
    else:
        renko_close = previous_renko_close

    buy_signal = renko_open < renko_close and previous_renko_open >= previous_renko_close
    sell_signal = renko_open > renko_close and previous_renko_open <= previous_renko_close
    return open_source, renko_open, renko_close, buy_signal, sell_signal


def protective_exit(
    *,
    is_long: bool,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    stop_price: float,
    take_profit_price: float,
) -> bool:
    """Return whether the confirmed bar touched either active protective level."""

    if is_long:
        return bar_low <= stop_price or bar_high >= take_profit_price
    return bar_high >= stop_price or bar_low <= take_profit_price


class RenkoAtrTrendReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 20.0
    enable_shorts: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0653
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.079


class RenkoAtrTrendReversal(Strategy):
    """ATR-sized recursive Renko crossing strategy migrated from FMZ 440713.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the source fixed quantity). A reversal
    closes the open position reduce-only first; the new side is deferred to
    ``on_position_closed`` and opens only once flat with no pending orders. The source
    percent stop/take-profit levels (from the Renko open) trigger a reduce-only close
    that latches (cancel open orders, keep closing) until flat with nothing pending. A
    position without recorded levels (e.g. after a restart) gets them rebuilt from the
    actual average entry price, or is closed when no strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat/pending-guarded
    reversal, restart level rebuild and exit latch.
    """

    def __init__(self, config: RenkoAtrTrendReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = PineAtr(int(config.atr_length))
        self._open_source = 0.0
        self._renko_open = 0.0
        self._renko_close = 0.0
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._pending_entry: tuple[OrderSide, float, float, float] | None = None
        self._exit_pending = False
        self._stopping = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        bar_open = bar.open.as_double()
        bar_high = bar.high.as_double()
        bar_low = bar.low.as_double()
        bar_close = bar.close.as_double()

        exiting = False
        if trade:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._pending_entry = None
            exiting = self._apply_protective_exit(bar_open, bar_high, bar_low)

        atr = self._atr.update(bar_high, bar_low, bar_close)
        if atr is None:
            return None

        previous_renko_open = self._renko_open
        previous_renko_close = self._renko_close
        (
            self._open_source,
            self._renko_open,
            self._renko_close,
            buy_signal,
            sell_signal,
        ) = renko_step(
            bar_open=bar_open,
            bar_close=bar_close,
            atr=atr,
            previous_open_source=self._open_source,
            previous_renko_open=previous_renko_open,
            previous_renko_close=previous_renko_close,
        )

        if not trade or exiting or self._has_pending():
            return buy_signal, sell_signal

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if buy_signal and not is_long:
            self._open_or_reverse(OrderSide.BUY, bar_close, opposite_open=is_short)
        elif sell_signal and self.config.enable_shorts and not is_short:
            self._open_or_reverse(OrderSide.SELL, bar_close, opposite_open=is_long)
        return buy_signal, sell_signal

    def _open_or_reverse(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        stop_price, take_profit_price = self._protection_levels(
            self._renko_open, is_long=side == OrderSide.BUY,
        )
        if opposite_open:
            self._pending_entry = (side, price, stop_price, take_profit_price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._stop_price = stop_price
        self._take_profit_price = take_profit_price
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only after the prior position is flat."""
        if self._stopping or self._pending_entry is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side, price, stop_price, take_profit_price = self._pending_entry
        self._pending_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = stop_price
        self._take_profit_price = take_profit_price
        self._enter(side, price)

    def _protection_levels(self, reference: float, *, is_long: bool) -> tuple[float, float]:
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        profit_fraction = float(self.config.take_profit_pct) / 100.0
        if is_long:
            return reference * (1.0 - stop_fraction), reference * (1.0 + profit_fraction)
        return reference * (1.0 + stop_fraction), reference * (1.0 - profit_fraction)

    def _apply_protective_exit(
        self,
        bar_open: float,
        bar_high: float,
        bar_low: float,
    ) -> bool:
        """Return True while a protective exit is in progress (no new entries)."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            return self._latch_exit(in_position)
        if not in_position:
            self._clear_protection()
            return False
        if self._stop_price is None or self._take_profit_price is None:
            if not self._rebuild_protection(is_long=is_long):
                return self._latch_exit(in_position)
        if protective_exit(
            is_long=is_long,
            bar_open=bar_open,
            bar_high=bar_high,
            bar_low=bar_low,
            stop_price=self._stop_price,
            take_profit_price=self._take_profit_price,
        ):
            self._clear_protection()
            return self._latch_exit(in_position)
        return False

    def _rebuild_protection(self, *, is_long: bool) -> bool:
        """Restore unrecorded levels (e.g. after a restart) from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_price, self._take_profit_price = self._protection_levels(entry, is_long=is_long)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_protection(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            self._clear_protection()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._stopping = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr = PineAtr(int(self.config.atr_length))
        self._open_source = 0.0
        self._renko_open = 0.0
        self._renko_close = 0.0
        self._clear_protection()
        self._pending_entry = None
        self._exit_pending = False
        self._stopping = False

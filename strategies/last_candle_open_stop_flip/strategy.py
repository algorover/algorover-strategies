from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "last-candle-open-stop-flip"


class LastCandleOpenStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_open_factor: PositiveFloat = 0.01
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LastCandleOpenStopFlip(Strategy):
    """Prior completed daily candle color flip with open-scaled stop.

    FMZ index 4741 (Last-Candle-Strategy.md). Long when prior daily ``open < close``,
    short when ``open > close``; stop distance ``stop_loss_open_factor * prior_open``
    from entry close. Pine ``strategy.exit`` ``profit=close`` is omitted (absolute
    currency profit equal to price level). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and defers the new side (with its stop level) until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    stop, checked on completed bars, closes reduce-only and latches (cancel open
    orders, keep closing) until flat with nothing pending; no entry on that path.
    After a restart with no recorded stop the level is rebuilt as
    ``avg_px_open * (1 -/+ stop_loss_open_factor)``; a net position without a
    strategy position record is closed via the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop exit latch and restart stop rebuild.
    """

    def __init__(self, config: LastCandleOpenStopFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_open_factor < 1.0:
            raise ValueError("stop_loss_open_factor must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        buy_sig, sell_sig, signal_day_open = signals
        close = bar.close.as_double()
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        stop = 0.0
        if signal_day_open is not None:
            dist = float(self.config.stop_loss_open_factor) * signal_day_open
            stop = close - dist if side == OrderSide.BUY else close + dist
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, stop)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._stop_price = 0.0
        if self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop)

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
        self._stop_price = 0.0
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # Restart without recorded stop state: rebuild from the actual average entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            factor = float(self.config.stop_loss_open_factor)
            self._stop_price = entry * (1.0 - factor) if is_long else entry * (1.0 + factor)
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()

        buy_sig = sell_sig = False
        signal_day_open: float | None = None
        if self._prev_open is not None and self._prev_close is not None:
            signal_day_open = self._prev_open
            buy_sig = self._prev_open < self._prev_close
            sell_sig = self._prev_open > self._prev_close

        self._prev_open = open_px
        self._prev_close = close
        if not trade:
            return None
        return buy_sig, sell_sig, signal_day_open

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._stop_price = stop
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_open = None
        self._prev_close = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

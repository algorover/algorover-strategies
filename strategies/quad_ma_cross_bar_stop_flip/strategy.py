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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quad-ma-cross-bar-stop-flip"


class QuadMaCrossBarStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1_length: PositiveInt = 20
    ma2_length: PositiveInt = 50
    ma3_length: PositiveInt = 100
    ma4_length: PositiveInt = 200
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuadMaCrossBarStopFlip(Strategy):
    """Quad SMA ribbon cross with MA4 filter and entry-bar stop flip.

    FMZ index 3772 (多周期均线交叉趋势跟踪策略-Multi-Period-Moving-Average-Crossover-Trend-Following-Strategy.md).
    Executable Pine: long when ``crossover(ma1, ma2)`` and ``close > ma4``; short when
    ``crossunder(ma1, ma2)`` and ``close < ma4``; stop at entry bar low/high; exit on
    opposite cross or stop. MA3(100) is plot-only. No backtest ``period`` in source —
    classic 20/50/200 ribbon on ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces
    Pine default sizing.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The entry-bar low/high stop is checked on every completed bar
    close; a hit cancels open orders and closes reduce-only, latching until flat with
    nothing pending. A position without a strategy record or without a recorded
    entry-bar stop (for example after a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit latch and restart protection.
    """

    def __init__(self, config: QuadMaCrossBarStopFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma1 = SimpleMovingAverage(int(config.ma1_length))
        self._ma2 = SimpleMovingAverage(int(config.ma2_length))
        self._ma3 = SimpleMovingAverage(int(config.ma3_length))
        self._ma4 = SimpleMovingAverage(int(config.ma4_length))
        self._prev_ma1: float | None = None
        self._prev_ma2: float | None = None
        self._stop_price_long = 0.0
        self._stop_price_short = 0.0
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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        buy_sig, sell_sig, exit_long, exit_short = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(close, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            self._stop_price_long = self._stop_price_short = 0.0

        if self._has_pending():
            return

        side = None
        if sell_sig and not is_short:
            side = OrderSide.SELL
        elif buy_sig and not is_long:
            side = OrderSide.BUY
        if side is not None:
            # The entry-bar stop is armed with the order; a reversal closes first and
            # opens only once actually flat.
            if side == OrderSide.BUY:
                self._stop_price_long, self._stop_price_short = low, 0.0
            else:
                self._stop_price_long, self._stop_price_short = 0.0, high
            if in_position:
                self._deferred_entry = (side, close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(side, close)
            return

        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price_long = 0.0
        elif exit_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price_short = 0.0

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Entry-bar stop on the close; a missing stop or strategy record means exit."""
        if self._strategy_entry() is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        stop = self._stop_price_long if is_long else self._stop_price_short
        if stop <= 0.0:
            # No recorded entry-bar stop (e.g. after a restart): exit rather than hold unprotected.
            return True
        return close < stop if is_long else close > stop

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        prev_ma1 = self._prev_ma1
        prev_ma2 = self._prev_ma2
        self._ma1.update_raw(close)
        self._ma2.update_raw(close)
        self._ma3.update_raw(close)
        self._ma4.update_raw(close)

        buy_sig = sell_sig = exit_long = exit_short = False
        if (
            trade
            and self._ma1.initialized
            and self._ma2.initialized
            and self._ma4.initialized
            and prev_ma1 is not None
            and prev_ma2 is not None
        ):
            ma1 = float(self._ma1.value)
            ma2 = float(self._ma2.value)
            ma4 = float(self._ma4.value)
            cross_up = prev_ma1 <= prev_ma2 and ma1 > ma2
            cross_dn = prev_ma1 >= prev_ma2 and ma1 < ma2
            buy_sig = cross_up and close > ma4
            sell_sig = cross_dn and close < ma4
            exit_long = cross_dn or (
                self._stop_price_long > 0.0 and close < self._stop_price_long
            )
            exit_short = cross_up or (
                self._stop_price_short > 0.0 and close > self._stop_price_short
            )

        if self._ma1.initialized and self._ma2.initialized:
            self._prev_ma1 = float(self._ma1.value)
            self._prev_ma2 = float(self._ma2.value)
        return buy_sig, sell_sig, exit_long, exit_short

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._ma1.reset()
        self._ma2.reset()
        self._ma3.reset()
        self._ma4.reset()
        self._prev_ma1 = None
        self._prev_ma2 = None
        self._stop_price_long = 0.0
        self._stop_price_short = 0.0
        self._exit_pending = False
        self._deferred_entry = None

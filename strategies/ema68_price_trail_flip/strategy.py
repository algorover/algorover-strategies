from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema68-price-trail-flip"


class Ema68PriceTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 136
    initial_stop_pct: PositiveFloat = 0.031
    trail_lock_pct: PositiveFloat = 0.0155
    warmup_days: PositiveInt = 180
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema68PriceTrailFlip(Strategy):
    """Price cross EMA 68 flip with percent trail stop and EMA exit.

    FMZ index 4641 (指数移动平均线交叉结合动态止损策略-EMA-Crossover-Strategy-with-
    Dynamic-Trailing-Stop-Loss.md). Long on ``crossover(close, ema68)``; short on
    ``crossunder``; initial stop ``initial_stop_pct`` ratchets to entry plus
    ``trail_lock_pct`` after favorable move; also exit when close crosses back through EMA.
    Pine point stops (20/10) converted to percent at BTC ~64.7k. Source ``period: 2d``
    (Binance unsupported) → ``1-DAY-LAST-EXTERNAL``; bar-count fields doubled
    (68→136 EMA, warmup 90→180). Review 2026-08-19: TF-remap length fix.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The percent stop and trail lock are anchored to the actual
    average entry price (``avg_px_open``); a stop, EMA recross exit, or a net position
    without a strategy position record cancels open orders and closes reduce-only through
    a persistent latch until actually flat with nothing pending. An opposite crossover
    while still positioned closes first and opens only in ``on_position_closed`` once flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, actual-fill stop anchor,
    exit latch and close-then-open flip.
    """

    def __init__(self, config: Ema68PriceTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.initial_stop_pct < 100:
            raise ValueError("initial_stop_pct must be at least 0.001 and below 100")
        if config.trail_lock_pct >= 100:
            raise ValueError("trail_lock_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._entry_price = 0.0
        self._trail_stop_price = 0.0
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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        ema_val = float(self._ema.value) if self._ema.initialized else 0.0
        init_pct = float(self.config.initial_stop_pct)
        lock_pct = float(self.config.trail_lock_pct)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = is_long or is_short
        exit_now = False
        if in_position:
            entry = self._position_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold.
                exit_now = True
            elif is_long:
                self._entry_price = entry
                # Percent levels compared scaled by 100 to avoid float boundary misses.
                level = 100.0 - init_pct
                if close * 100.0 >= entry * (100.0 + init_pct):
                    level = 100.0 + lock_pct
                self._trail_stop_price = entry * level / 100.0
                exit_now = low * 100.0 <= entry * level or (
                    self._ema.initialized and close < ema_val
                )
            else:
                self._entry_price = entry
                level = 100.0 + init_pct
                if close * 100.0 <= entry * (100.0 - init_pct):
                    level = 100.0 - lock_pct
                self._trail_stop_price = entry * level / 100.0
                exit_now = high * 100.0 >= entry * level or (
                    self._ema.initialized and close > ema_val
                )

        exiting = False
        if self._exit_pending or exit_now:
            exiting = self._latch_exit(in_position)
            if not exiting:
                is_long = is_short = in_position = False

        buy_sig, sell_sig = self._advance(bar, trade=True)
        if exiting or self._has_pending():
            return

        side = None
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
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

    def _position_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_state()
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ema = self._prev_ema
        self._ema.update_raw(close)
        buy_sig = sell_sig = False
        if trade and self._ema.initialized and prev_close is not None and prev_ema is not None:
            ema_val = float(self._ema.value)
            buy_sig = prev_close <= prev_ema and close > ema_val
            sell_sig = prev_close >= prev_ema and close < ema_val
        if self._ema.initialized:
            self._prev_ema = float(self._ema.value)
        self._prev_close = close
        return buy_sig, sell_sig

    def _clear_state(self) -> None:
        self._entry_price = 0.0
        self._trail_stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema.reset()
        self._prev_close = None
        self._prev_ema = None
        self._clear_state()

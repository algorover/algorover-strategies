from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema200-reclaim-ema20-pct-exit-flip"


class Ema200ReclaimEma20PctExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema20_period: PositiveInt = 20
    ema50_period: PositiveInt = 50
    ema100_period: PositiveInt = 100
    ema200_period: PositiveInt = 200
    exit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 250
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema200ReclaimEma20PctExitFlip(Strategy):
    """EMA200 reclaim with EMA20 confirmation and percent profit exit.

    FMZ index 4199 (Multi-EMA-Crossover-with-Camarilla-Support-Resistance-Trend-
    Trading-System.md). Long when close crosses above EMA200 with close above EMA20;
    short mirror below. Exit on ``exit_pct`` profit from entry (Pine default
    ``Percentage Movement`` 1.0%; mintick point mode omitted for crypto scale).
    Camarilla/CPR levels are plot-only in source. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An entry while a position is open closes
    reduce-only first and opens in ``on_position_closed`` only when flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema200ReclaimEma20PctExitFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema20 = ExponentialMovingAverage(int(config.ema20_period))
        self._ema50 = ExponentialMovingAverage(int(config.ema50_period))
        self._ema100 = ExponentialMovingAverage(int(config.ema100_period))
        self._ema200 = ExponentialMovingAverage(int(config.ema200_period))
        self._prev_close: float | None = None
        self._entry_price = 0.0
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
        close = bar.close.as_double()
        signals = self._advance(close, trade=True)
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
            self._entry_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, long_exit, short_exit = signals

        closing = (is_long and long_exit) or (is_short and short_exit)
        if closing:
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
        holds_long = is_long and not closing
        holds_short = is_short and not closing

        if long_entry and not holds_long:
            side = OrderSide.BUY
        elif short_entry and not holds_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the current side first; open only once actually flat.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)
        self._entry_price = price

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        prev_close = self._prev_close
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._ema100.update_raw(close)
        self._ema200.update_raw(close)
        if not all(
            x.initialized
            for x in (self._ema20, self._ema50, self._ema100, self._ema200)
        ):
            return None
        ema20 = float(self._ema20.value)
        ema200 = float(self._ema200.value)
        long_entry = short_entry = long_exit = short_exit = False
        if trade and prev_close is not None:
            long_entry = close > ema200 and close > ema20 and prev_close <= ema200
            short_entry = close < ema200 and close < ema20 and prev_close >= ema200
            if self._entry_price > 0.0:
                pct = float(self.config.exit_pct)
                if self.portfolio.is_net_long(self.config.instrument_id):
                    gain_pct = (close - self._entry_price) / self._entry_price * 100.0
                    long_exit = gain_pct >= pct
                elif self.portfolio.is_net_short(self.config.instrument_id):
                    gain_pct = (self._entry_price - close) / self._entry_price * 100.0
                    short_exit = gain_pct >= pct
        self._prev_close = close
        if not trade:
            return False, False, False, False
        return long_entry, short_entry, long_exit, short_exit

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
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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
        self._ema20.reset()
        self._ema50.reset()
        self._ema100.reset()
        self._ema200.reset()
        self._prev_close = None
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fractal-smma-atr-trail"


def smma_next(prev: float | None, value: float, length: int, seed_sum: float, seed_count: int) -> tuple[float, float, int]:
    if prev is None:
        seed_sum += value
        seed_count += 1
        if seed_count < length:
            return seed_sum / seed_count, seed_sum, seed_count
        return seed_sum / length, 0.0, length
    return (prev * (length - 1) + value) / length, seed_sum, seed_count


class FractalSmmaAtrTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smma_period: PositiveInt = 30
    trailing_stop_coef: PositiveFloat = 2.7
    atr_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FractalSmmaAtrTrail(Strategy):
    """Fractal reversal entries filtered by SMMA with ATR trailing stop.

    FMZ index 3023 (FX-Strategy-Based-on-Fractal-Waves-and-SMMA.md). Executable
    Pine: low fractal (center bar 2) with prior close below SMMA(30) -> long;
    high fractal with prior close above SMMA -> short. ATR(10)*2.7 stop refreshed
    each bar via strategy.exit. Stop-loss percent input and fractal_period input
    are unused in Pine. Date-window duplicate entries ignored. Source period 1d.

    Changelog 2026-08-13: fractal window includes current bar; SMMA filter uses
    close[1] vs SMMA computed with current close (Pine smma(close) on signal bar).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip (or a trailing-stop exit followed by an opposite
    signal) closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The ATR trail
    is re-anchored to the close every bar, so it is not a fixed loss bound; the added
    ``stop_loss_pct`` loss exit (not in the source) is measured from the actual average
    entry price (``avg_px_open``) on completed bars, so it is rebuilt after a restart
    (a missing trail level is rebuilt from the close and ATR). A ``stop_loss_pct`` hit
    cancels open orders and latches reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FractalSmmaAtrTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period)
        self._smma: float | None = None
        self._smma_seed_sum = 0.0
        self._smma_seed_count = 0
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._prev_close: float | None = None
        self._stop_price = 0.0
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_close = self._prev_close
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        smma_after, self._smma_seed_sum, self._smma_seed_count = smma_next(
            self._smma,
            close,
            int(self.config.smma_period),
            self._smma_seed_sum,
            self._smma_seed_count,
        )
        long_sig, short_sig = self._fractal_signals(prev_close, smma_after)
        self._smma = smma_after
        self.atr.update_raw(high, low, close)
        self._prev_close = close
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self.atr.initialized or self._smma is None or prev_close is None:
            return
        if self._has_pending():
            return

        closing = False
        if in_position:
            if self._stop_price <= 0.0:
                # No recorded trail level (restart): rebuild it from this close.
                self._refresh_trail(close, is_long=is_long)
            elif is_long and low <= self._stop_price:
                self._flatten()
                closing = True
            elif is_short and high >= self._stop_price:
                self._flatten()
                closing = True
            else:
                self._refresh_trail(close, is_long=is_long)

        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _refresh_trail(self, close: float, *, is_long: bool) -> None:
        atr = float(self.atr.value)
        if is_long:
            self._stop_price = close - atr * float(self.config.trailing_stop_coef)
        else:
            self._stop_price = close + atr * float(self.config.trailing_stop_coef)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)
        self._refresh_trail(price, is_long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _fractal_signals(self, prev_close: float | None, smma_after: float | None) -> tuple[bool, bool]:
        if len(self._highs) < 5 or len(self._lows) < 5:
            return False, False
        highs = list(self._highs)
        lows = list(self._lows)
        high_fractal = (
            highs[-3] > highs[-4]
            and highs[-3] > highs[-2]
            and highs[-3] > highs[-5]
            and highs[-3] > highs[-1]
        )
        low_fractal = (
            lows[-3] < lows[-4]
            and lows[-3] < lows[-2]
            and lows[-3] < lows[-5]
            and lows[-3] < lows[-1]
        )
        if prev_close is None or smma_after is None:
            return False, False
        long_sig = low_fractal and prev_close < smma_after
        short_sig = high_fractal and prev_close > smma_after
        return long_sig, short_sig

    def _update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._smma, self._smma_seed_sum, self._smma_seed_count = smma_next(
            self._smma,
            close,
            int(self.config.smma_period),
            self._smma_seed_sum,
            self._smma_seed_count,
        )
        self.atr.update_raw(high, low, close)
        self._prev_close = close

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._smma = None
        self._smma_seed_sum = 0.0
        self._smma_seed_count = 0
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

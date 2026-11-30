from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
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


STRATEGY_SLUG = "swing-low-three-line-atr-bracket-long"


class SwingLowThreeLineAtrBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_lookback: PositiveInt = 12
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 2.0
    target_atr_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SwingLowThreeLineAtrBracketLong(Strategy):
    """Swing low or three-line strike long with ATR bracket exits.

    FMZ index 4705 (日内多头突破策略-Intraday-Bullish-Breakout-Strategy.md). Long when
    current or prior bar marks a 12-bar swing low, or a bullish three-line strike
    (three bearish bars then close above prior open). ATR multiples set stop and
    target from the signal close. ``ExaustionLow`` plot-only omitted. No source
    ``period`` — ``1-HOUR-LAST-EXTERNAL`` intraday default.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. When the ATR bracket closes the position on a bar that is
    also an entry signal, the new entry is deferred until ``on_position_closed`` proves
    the account flat with no pending orders. Because the bracket is re-anchored on later
    entry signals, the added ``stop_loss_pct`` loss exit (not in the source) checks the
    actual average entry price on every completed bar and latches (cancel open orders,
    keep closing) until flat with nothing pending; a long without recorded bracket levels
    (restart) is closed through the same latch.

    Changelog:
    - 2026-08-19: initial port.
    - 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit, exit
      latch and restart protection.
    """

    def __init__(self, config: SwingLowThreeLineAtrBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.swing_lookback)
        self._lows: deque[float] = deque(maxlen=lb)
        self._opens: deque[float] = deque(maxlen=4)
        self._closes: deque[float] = deque(maxlen=4)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._armed = False
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0
        self._prev_low: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        stop_hit = is_long and (
            self._target_price <= 0.0
            or self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=True)
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        entry_sig, close, low, high = signals
        closing = False
        if is_long and (close >= self._target_price or close <= self._stop_price):
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True

        if entry_sig and self._armed and (closing or not is_long):
            if closing:
                # Open again only once the bracket close has left the account flat.
                self._deferred_entry = (OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            is_long = True
        elif closing:
            is_long = False

        if is_long and entry_sig:
            self._entry_price = close
            atr_val = float(self._atr.value)
            self._stop_price = self._entry_price - float(self.config.stop_atr_mult) * atr_val
            self._target_price = self._entry_price + float(self.config.target_atr_mult) * atr_val

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, float, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._atr.update_raw(high, low, close)
        self._lows.append(low)
        self._opens.append(open_)
        self._closes.append(close)

        lb = int(self.config.swing_lookback)
        if len(self._lows) < lb or not self._atr.initialized:
            self._prev_low = low
            return None

        window_low = min(self._lows)
        swing_low = low == window_low or (
            self._prev_low is not None and self._prev_low == window_low
        )
        three_line = False
        if len(self._opens) >= 4 and len(self._closes) >= 4:
            o = list(self._opens)
            c = list(self._closes)
            three_line = (
                c[-4] < o[-4]
                and c[-3] < o[-3]
                and c[-2] < o[-2]
                and close > o[-2]
            )

        signal = swing_low or three_line
        if signal:
            self._armed = True
            self._entry_price = close

        self._prev_low = low
        if not trade:
            return None
        entry_sig = self._armed and signal
        return entry_sig, close, low, high

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._lows.clear()
        self._opens.clear()
        self._closes.clear()
        self._atr.reset()
        self._armed = False
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0
        self._prev_low = None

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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-atr-dual-stop-breakout"


class DonchianAtrDualStopBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    high_period: PositiveInt = 168
    low_period: PositiveInt = 168
    trailing_atr_period: PositiveInt = 10
    trailing_atr_multiplier: PositiveFloat = 8.0
    fix_atr_period: PositiveInt = 10
    fix_atr_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianAtrDualStopBreakout(Strategy):
    """Donchian breakout with fixed and ATR trailing combined stops.

    FMZ index 3636 (Trend-Tracking-Breakout-Strategy.md). Pine
    ``crossover(close, highest(high, L)[1])`` / ``crossunder(close, lowest(low, L)[1])``;
    ``strategy.exit`` stop ``max(fixedStop, trailingStop)``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Pine risk-based sizing replaced with managed ``order_fraction``.
    Buy-stop ``strategy.entry(..., stop=channel)`` approximated as market on crossover bar.

    Changelog 2026-08-17: initial port.
    Changelog 2026-08-17: ``crossover(close, highest[1])`` uses prev channel
    vs prev close; ATR stops reset only on a new position, not a repeat breakout.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite breakout closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The
    combined fixed/trailing ATR stop is the risk exit: it cancels open orders and closes
    reduce-only, then latches (keep closing) until flat with nothing pending; no entry is
    taken on the bar of a stop exit.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(self, config: DonchianAtrDualStopBreakoutConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hp = int(config.high_period)
        lp = int(config.low_period)
        self._highs: deque[float] = deque(maxlen=hp + 1)
        self._lows: deque[float] = deque(maxlen=lp + 1)
        self._trail_atr = AverageTrueRange(int(config.trailing_atr_period), ma_type=MovingAverageType.WILDER)
        self._fix_atr = AverageTrueRange(int(config.fix_atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_channel_high: float | None = None
        self._prev_channel_low: float | None = None
        self._trail_stop: float | None = None
        self._fixed_stop: float | None = None
        self._side: int = 0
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if signals is None:
            return

        long_sig, short_sig = signals
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        stop = self._combined_stop()
        if stop is not None and ((is_long and low <= stop) or (is_short and high >= stop)):
            self._reset_stops()
            self._latch_exit(True)
            return

        if is_long and self._trail_atr.initialized:
            candidate = close - float(self.config.trailing_atr_multiplier) * float(self._trail_atr.value)
            self._trail_stop = candidate if self._trail_stop is None else max(candidate, self._trail_stop)
        elif is_short and self._trail_atr.initialized:
            candidate = close + float(self.config.trailing_atr_multiplier) * float(self._trail_atr.value)
            self._trail_stop = candidate if self._trail_stop is None else min(candidate, self._trail_stop)

        if not (long_sig or short_sig):
            return
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        same = is_long if long_sig else is_short
        opposite = is_short if long_sig else is_long
        if not same and not opposite and self._has_pending():
            return
        sign = 1.0 if long_sig else -1.0
        self._side = int(sign)
        if same:
            return
        # New position: stops restart from the signal close, as in the source.
        if self._fix_atr.initialized:
            self._fixed_stop = close - sign * float(self.config.fix_atr_multiplier) * float(self._fix_atr.value)
        if self._trail_atr.initialized:
            self._trail_stop = close - sign * float(self.config.trailing_atr_multiplier) * float(self._trail_atr.value)
        if opposite:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _combined_stop(self) -> float | None:
        if self._fixed_stop is None and self._trail_stop is None:
            return None
        if self._side >= 0:
            if self._fixed_stop is None:
                return self._trail_stop
            if self._trail_stop is None:
                return self._fixed_stop
            return max(self._fixed_stop, self._trail_stop)
        if self._fixed_stop is None:
            return self._trail_stop
        if self._trail_stop is None:
            return self._fixed_stop
        return min(self._fixed_stop, self._trail_stop)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_channel_high = self._prev_channel_high
        prev_channel_low = self._prev_channel_low

        self._trail_atr.update_raw(high, low, close)
        self._fix_atr.update_raw(high, low, close)

        channel_high = channel_low = None
        hp = int(self.config.high_period)
        lp = int(self.config.low_period)
        if len(self._highs) >= hp:
            channel_high = max(list(self._highs)[-hp:])
        if len(self._lows) >= lp:
            channel_low = min(list(self._lows)[-lp:])

        long_sig = short_sig = False
        if (
            trade
            and prev_close is not None
            and channel_high is not None
            and channel_low is not None
            and prev_channel_high is not None
            and prev_channel_low is not None
        ):
            long_sig = prev_close <= prev_channel_high and close > channel_high
            short_sig = prev_close >= prev_channel_low and close < channel_low

        self._highs.append(high)
        self._lows.append(low)
        self._prev_close = close
        self._prev_channel_high = channel_high
        self._prev_channel_low = channel_low

        if not self._trail_atr.initialized:
            return None
        return long_sig, short_sig

    def _reset_stops(self) -> None:
        self._trail_stop = None
        self._fixed_stop = None
        self._side = 0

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
        self._highs.clear()
        self._lows.clear()
        self._trail_atr.reset()
        self._fix_atr.reset()
        self._prev_close = None
        self._prev_channel_high = None
        self._prev_channel_low = None
        self._reset_stops()
        self._exit_pending = False
        self._deferred_entry = None

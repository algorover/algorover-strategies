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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-candle-confirm-flip"


class _PineSupertrend:
    """Pine v5 ``ta.supertrend`` (direction -1 uptrend, 1 downtrend)."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        basic_upper = middle + self.factor * self.atr
        basic_lower = middle - self.factor * self.atr
        if self.supertrend is None:
            self.upper_band = basic_upper
            self.lower_band = basic_lower
            self.supertrend = basic_upper
            self.direction = 1
            return self.direction

        assert self.upper_band is not None
        assert self.lower_band is not None
        assert previous_close is not None
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        previous_supertrend = self.supertrend
        self.lower_band = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        self.upper_band = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        if previous_supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        return self.direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


class SupertrendCandleConfirmFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    confirm_window_min: PositiveInt = 15
    confirm_window_max: PositiveInt = 19
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendCandleConfirmFlip(Strategy):
    """Supertrend flips plus delayed three-candle confirmation entries.

    FMZ index 3733 (Enhanced-Trend-Multi-Signal-Dynamic-Trading-Strategy.md).
    On SuperTrend direction change Pine maps ``supertrendDirection > 0 ? 1 : -1``
    to long/short entries; additional long/short signals fire 15–19 bars after
    the opposite flip when three consecutive bullish/bearish candles align.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    2026-08-17: match Pine ``lastShortTime`` / ``lastLongTime`` by refreshing the
    active side's bar index on every bar while ``direction`` persists, not only on
    the flip bar.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the account-balance ``notional_fraction``). A
    signal against an open position closes it reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending.
    ``on_stop`` cancels orders and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and shutdown close.
    """

    def __init__(self, config: SupertrendCandleConfirmFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.confirm_window_min > config.confirm_window_max:
            raise ValueError("confirm_window_min must be <= confirm_window_max")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend = _PineSupertrend(
            int(config.atr_period),
            float(config.supertrend_factor),
        )
        self._prev_st_direction: int | None = None
        self._trade_direction: int | None = None
        self._bar_index = 0
        self._last_short_bar: int | None = None
        self._last_long_bar: int | None = None
        self._candles: deque[tuple[float, float]] = deque(maxlen=3)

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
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
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig:
            side = OrderSide.BUY if not is_long else None
            opposite = is_short
        elif short_sig:
            side = OrderSide.SELL if not is_short else None
            opposite = is_long
        else:
            return
        if side is None:
            return
        if opposite:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        st_direction = self._supertrend.update(high, low, close)
        if st_direction is None:
            return None

        long_sig = False
        short_sig = False
        if trade and self._prev_st_direction is not None and self._prev_st_direction != st_direction:
            self._trade_direction = 1 if st_direction > 0 else -1
            if self._trade_direction == -1:
                short_sig = True
            elif self._trade_direction == 1:
                long_sig = True

        if trade and self._trade_direction is not None:
            if self._trade_direction == -1:
                self._last_short_bar = self._bar_index
            elif self._trade_direction == 1:
                self._last_long_bar = self._bar_index

        self._candles.append((open_, close))
        if trade and len(self._candles) == 3:
            bullish = all(c > o for o, c in self._candles)
            bearish = all(c < o for o, c in self._candles)
            wmin = int(self.config.confirm_window_min)
            wmax = int(self.config.confirm_window_max)
            if self._last_short_bar is not None:
                offset = self._bar_index - self._last_short_bar
                if wmin <= offset <= wmax and bullish:
                    long_sig = True
            if self._last_long_bar is not None:
                offset = self._bar_index - self._last_long_bar
                if wmin <= offset <= wmax and bearish:
                    short_sig = True

        self._prev_st_direction = st_direction
        self._bar_index += 1
        if not trade:
            return None
        return long_sig, short_sig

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend.reset()
        self._prev_st_direction = None
        self._trade_direction = None
        self._bar_index = 0
        self._last_short_bar = None
        self._last_long_bar = None
        self._candles.clear()

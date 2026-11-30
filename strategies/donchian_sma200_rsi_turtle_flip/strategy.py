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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-sma200-rsi-turtle-flip"


class DonchianSma200RsiTurtleFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_entry_length: PositiveInt = 15
    donchian_exit_length: PositiveInt = 5
    atr_period: PositiveInt = 10
    sma_period: PositiveInt = 200
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_multiplier_stop: PositiveFloat = 2.0
    atr_multiplier_add: PositiveFloat = 1.0
    max_units: PositiveInt = 3
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DonchianSma200RsiTurtleFlip(Strategy):
    """Donchian turtle breakout with SMA200/RSI filters, pyramid adds, and ATR trail.

    FMZ index 3719 (增强型动态通道突破趋势跟踪交易系统-Enhanced-Dynamic-Channel-Breakout-Trend-Following-Trading-System.md).
    Long when ``high > donchianHiEntry[1]``, close above SMA200, RSI < 70; short symmetric.
    Exit on opposite Donchian exit channel; ATR trailing stop ratchets with position.
    Pyramid adds when price advances ``atr_multiplier_add * ATR`` up to ``max_units``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine ATR-based sizing replaced with
    managed ``order_fraction`` per unit; unit cap tracked internally under NETTING.

    Topology: cross-event pyramid with close-then-open reversal. The first unit and every
    add are separate market orders, at most one per bar and never while any order is live
    (``_has_pending`` gates entries and adds), so there are no same-event legs. Each unit
    goes through the shared managed capital-fraction decision with the Runtime exposure
    snapshot (filled gross plus reserved opening orders). Units are bounded by
    ``max_units`` with the static invariant
    ``order_fraction * max_units <= max_total_exposure_fraction <= 1``; the current-equity
    cap rejects a further unit independently of the unit counter. An opposite breakout
    closes reduce-only first and defers the new first unit until ``on_position_closed``
    proves the account flat with no pending orders. The source ATR trailing stop and
    exit-channel breaks close the actual position reduce-only and latch (cancel orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed per-unit sizing, bounded units,
    close-then-open reversal, exit latch; average entry read from the strategy's open
    position (the previous ``cache.position(instrument_id)`` call raised TypeError).
    Changelog 2026-08-17: initial port.
    """

    def __init__(self, config: DonchianSma200RsiTurtleFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("exposure envelope must not exceed 1")
        if config.order_fraction * int(config.max_units) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_units exceeds exposure envelope")
        if not config.rsi_oversold < config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        entry_len = int(config.donchian_entry_length)
        exit_len = int(config.donchian_exit_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=entry_len)
        self._lows: deque[float] = deque(maxlen=entry_len)
        self._exit_highs: deque[float] = deque(maxlen=exit_len)
        self._exit_lows: deque[float] = deque(maxlen=exit_len)
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_entry_high: float | None = None
        self._prev_entry_low: float | None = None
        self._prev_exit_high: float | None = None
        self._prev_exit_low: float | None = None
        self._trail_stop: float | None = None
        self._units = 0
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # Indicators advance on every bar, including latched-exit bars.
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif is_long and self._trail_stop is not None and low <= self._trail_stop:
            self._latch_exit(True)
            return
        elif is_short and self._trail_stop is not None and high >= self._trail_stop:
            self._latch_exit(True)
            return

        if signals is None:
            return

        long_entry, short_entry, long_exit, short_exit, add_long, add_short = signals

        if (is_long and long_exit) or (is_short and short_exit):
            self._latch_exit(True)
            return

        if self._has_pending():
            return

        if long_entry and not is_long:
            if is_short:
                self._defer_reversal(OrderSide.BUY, close)
            else:
                self._open_first_unit(OrderSide.BUY, close)
            return
        if short_entry and not is_short:
            if is_long:
                self._defer_reversal(OrderSide.SELL, close)
            else:
                self._open_first_unit(OrderSide.SELL, close)
            return

        avg_px = self._avg_px()

        if is_long and add_long and self._units < int(self.config.max_units):
            if self._enter(OrderSide.BUY, close):
                self._units += 1
        elif is_short and add_short and self._units < int(self.config.max_units):
            if self._enter(OrderSide.SELL, close):
                self._units += 1

        if is_long and self._atr.initialized:
            stop = (avg_px if avg_px is not None else close) - float(self.config.atr_multiplier_stop) * float(
                self._atr.value
            )
            self._trail_stop = stop if self._trail_stop is None else max(self._trail_stop, stop)
        elif is_short and self._atr.initialized:
            stop = (avg_px if avg_px is not None else close) + float(self.config.atr_multiplier_stop) * float(
                self._atr.value
            )
            self._trail_stop = stop if self._trail_stop is None else min(self._trail_stop, stop)

    def _open_first_unit(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._units = 1
            self._reset_trail(long=side == OrderSide.BUY, close=close)

    def _defer_reversal(self, side: OrderSide, close: float) -> None:
        """Close the opposite side reduce-only; open only once actually flat."""
        self._flatten()
        self._deferred_entry = (side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_first_unit(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._trail_stop = None
        self._units = 0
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        prev_entry_high = self._prev_entry_high
        prev_entry_low = self._prev_entry_low
        prev_exit_high = self._prev_exit_high
        prev_exit_low = self._prev_exit_low

        self._sma.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)

        entry_high = max(self._highs) if len(self._highs) >= int(self.config.donchian_entry_length) else None
        entry_low = min(self._lows) if len(self._lows) >= int(self.config.donchian_entry_length) else None
        exit_high = max(self._exit_highs) if len(self._exit_highs) >= int(self.config.donchian_exit_length) else None
        exit_low = min(self._exit_lows) if len(self._exit_lows) >= int(self.config.donchian_exit_length) else None

        self._highs.append(high)
        self._lows.append(low)
        self._exit_highs.append(high)
        self._exit_lows.append(low)

        if not self._sma.initialized or not self._rsi.initialized or not self._atr.initialized:
            self._prev_entry_high = entry_high
            self._prev_entry_low = entry_low
            self._prev_exit_high = exit_high
            self._prev_exit_low = exit_low
            return None

        long_entry = short_entry = long_exit = short_exit = add_long = add_short = False
        if trade and prev_entry_high is not None and prev_entry_low is not None:
            long_entry = high > prev_entry_high and close > float(self._sma.value) and float(self._rsi.value) < float(
                self.config.rsi_overbought
            )
            short_entry = low < prev_entry_low and close < float(self._sma.value) and float(self._rsi.value) > float(
                self.config.rsi_oversold
            )
        if trade and prev_exit_high is not None and prev_exit_low is not None:
            long_exit = low < prev_exit_low
            short_exit = high > prev_exit_high

        if trade:
            avg_px = self._avg_px()
            if avg_px is not None:
                add_dist = float(self.config.atr_multiplier_add) * float(self._atr.value)
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)
                if is_long and self._units < int(self.config.max_units):
                    add_long = high > avg_px + add_dist
                if is_short and self._units < int(self.config.max_units):
                    add_short = low < avg_px - add_dist

        self._prev_entry_high = entry_high
        self._prev_entry_low = entry_low
        self._prev_exit_high = exit_high
        self._prev_exit_low = exit_low
        if not trade:
            return None
        return long_entry, short_entry, long_exit, short_exit, add_long, add_short

    def _avg_px(self) -> float | None:
        if self.cache is None:
            return None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_trail(self, *, long: bool, close: float) -> None:
        if not self._atr.initialized:
            self._trail_stop = None
            return
        offset = float(self.config.atr_multiplier_stop) * float(self._atr.value)
        self._trail_stop = close - offset if long else close + offset

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._trail_stop = None
        self._units = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        return True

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
        self._exit_highs.clear()
        self._exit_lows.clear()
        self._sma.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_entry_high = None
        self._prev_entry_low = None
        self._prev_exit_high = None
        self._prev_exit_low = None
        self._trail_stop = None
        self._units = 0
        self._exit_pending = False
        self._deferred_entry = None

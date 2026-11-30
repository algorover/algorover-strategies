from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _MacdHist:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.hist = 0.0
        self._history: deque[float] = deque(maxlen=5)

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            return
        self.hist = macd - float(self._signal.value)
        self._history.append(self.hist)

    @property
    def initialized(self) -> bool:
        return len(self._history) == self._history.maxlen

    def hist_all_negative(self) -> bool:
        return len(self._history) == 5 and all(h < 0.0 for h in self._history)

    def hist_all_positive(self) -> bool:
        return len(self._history) == 5 and all(h > 0.0 for h in self._history)


STRATEGY_SLUG = "rsi-td-macd-bb-trail-flip"


class RsiTdMacdBbTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_difference: float = -7.0
    bb_length: PositiveInt = 20
    bb_stddev: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    trail_trigger_pct: PositiveFloat = 1.0
    trail_offset_pct: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 2.5
    use_stop_loss: bool = False
    loss_exit_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiTdMacdBbTrailFlip(Strategy):
    """RSI, TD sequence, MACD histogram, and Bollinger combo with trailing exit.

    FMZ index 3823 (Multi-factor-Momentum-Rotation-Strategy.md). Buy when TD==2,
    five negative MACD histogram bars, RSI at or below 50+rsi_difference, and
    price not above upper BB; sell on mirrored legs. Trailing stop uses Pine
    point distances (500/100) converted to entry-price percent (~1%/0.2% at
    majors). Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``loss_exit_pct`` loss exit (not in the source;
    always on, independent of the optional source ``use_stop_loss`` stop) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending. After a restart the trailing anchor is rebuilt from ``avg_px_open``. An entry
    signal on the bar a trailing/hard stop closes the opposite side is deferred until
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, loss_exit_pct loss exit,
    exit latch and close-then-open entries.
    Changelog 2026-08-17: review TD ref close[4]→_closes[-4]; trail pct from points.
    """

    def __init__(self, config: RsiTdMacdBbTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.loss_exit_pct < 100:
            raise ValueError("loss_exit_pct must be at least 0.1 and below 100")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.01 <= config.trail_offset_pct < 100:
            raise ValueError("trail_offset_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = max(int(config.bb_length), int(config.macd_slow), int(config.rsi_length)) + 10
        self._closes: deque[float] = deque(maxlen=hist)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd = _MacdHist(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._td = 0
        self._ts = 0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_active = False
        self._peak_price = 0.0
        self._trough_price = 0.0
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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or self._loss_exit_hit(entry, high, low, is_long=is_long):
                self._exit_pending = True
            elif self._entry_price <= 0.0:
                # Restart without trail state: rebuild the anchor from the actual fill.
                self._entry_price = entry
                self._peak_price = entry
                self._trough_price = entry
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            self._reset_trail()
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        buy_sig, sell_sig = signals
        closed = False
        if is_long and self._manage_long_trail(high, low):
            is_long = False
            closed = True
        if is_short and self._manage_short_trail(high, low):
            is_short = False
            closed = True

        side = None
        if buy_sig and not is_long and not is_short:
            side = OrderSide.BUY
        elif sell_sig and not is_long and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if closed:
            # Open only after the closed side is actually flat with nothing pending.
            self._deferred_entry = (side, close)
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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.loss_exit_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        if len(self._closes) >= 4:
            ref = self._closes[-4]
            if close > ref:
                self._td += 1
                self._ts = 0
            elif close < ref:
                self._ts += 1
                self._td = 0
            else:
                self._td = 0
                self._ts = 0
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._macd.update(close)

        bb_len = int(self.config.bb_length)
        if (
            len(self._closes) < bb_len
            or not self._rsi.initialized
            or not self._macd.initialized
        ):
            return None

        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = float(self.config.bb_stddev) * pstdev(window)
        upper = basis + dev
        lower = basis - dev

        rsi_up = 50.0 + float(self.config.rsi_difference)
        rsi_down = 50.0 - float(self.config.rsi_difference)
        rsi_val = float(self._rsi.value)

        buy_sig = (
            self._td == 2
            and self._macd.hist_all_negative()
            and rsi_val <= rsi_up
            and close <= upper
        )
        sell_sig = (
            self._ts == 2
            and self._macd.hist_all_positive()
            and rsi_val >= rsi_down
            and close >= lower
        )
        return buy_sig, sell_sig

    def _manage_long_trail(self, high: float, low: float) -> bool:
        trigger = float(self.config.trail_trigger_pct) / 100.0
        offset = float(self.config.trail_offset_pct) / 100.0
        stop_pct = float(self.config.stop_loss_pct) / 100.0

        if self.config.use_stop_loss and self._entry_price > 0.0:
            hard_stop = self._entry_price * (1.0 - stop_pct)
            if low <= hard_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trail()
                return True

        if self._entry_price > 0.0 and high >= self._entry_price * (1.0 + trigger):
            self._trail_active = True
        if self._trail_active:
            self._peak_price = max(self._peak_price, high)
            trail_stop = self._peak_price * (1.0 - offset)
            self._stop_price = max(self._stop_price, trail_stop)
            if low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trail()
                return True
        return False

    def _manage_short_trail(self, high: float, low: float) -> bool:
        trigger = float(self.config.trail_trigger_pct) / 100.0
        offset = float(self.config.trail_offset_pct) / 100.0
        stop_pct = float(self.config.stop_loss_pct) / 100.0

        if self.config.use_stop_loss and self._entry_price > 0.0:
            hard_stop = self._entry_price * (1.0 + stop_pct)
            if high >= hard_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trail()
                return True

        if self._entry_price > 0.0 and low <= self._entry_price * (1.0 - trigger):
            self._trail_active = True
        if self._trail_active:
            self._trough_price = self._trough_price or low
            self._trough_price = min(self._trough_price, low)
            trail_stop = self._trough_price * (1.0 + offset)
            if self._stop_price == 0.0:
                self._stop_price = trail_stop
            else:
                self._stop_price = min(self._stop_price, trail_stop)
            if high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trail()
                return True
        return False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._entry_price = price
        self._trail_active = False
        self._peak_price = price
        self._trough_price = price
        self._stop_price = 0.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _reset_trail(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_active = False
        self._peak_price = 0.0
        self._trough_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
        self._closes.clear()
        self._rsi = RelativeStrengthIndex(int(self.config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd = _MacdHist(int(self.config.macd_fast), int(self.config.macd_slow), int(self.config.macd_signal))
        self._td = self._ts = 0
        self._reset_trail()
        self._exit_pending = False
        self._deferred_entry = None

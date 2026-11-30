from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    AverageTrueRange,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


STRATEGY_SLUG = "orb-pdh-rsi-vol-breakout-bracket-flip"


class OrbPdhRsiVolBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    orb_session_start_hour: PositiveInt = 9
    orb_session_start_minute: PositiveInt = 15
    orb_session_end_hour: PositiveInt = 9
    orb_session_end_minute: PositiveInt = 30
    atr_length: PositiveInt = 14
    stop_lookback: PositiveInt = 7
    stop_atr_mult: PositiveFloat = 1.0
    rsi_length: PositiveInt = 14
    rsi_bullish: PositiveFloat = 50.0
    rsi_bearish: PositiveFloat = 50.0
    volume_avg_length: PositiveInt = 20
    volume_threshold_mult: PositiveFloat = 1.0
    ignore_momentum_volume: bool = False
    rr_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrbPdhRsiVolBreakoutBracketFlip(Strategy):
    """Opening-range and previous-day breakout with RSI/volume filters.

    FMZ index 5717 (ORB strategy despite MA-breakout title). Long on confirmed
    close crossing ORB high or previous-day high with green candle plus RSI>50
    and volume spike; short on ORB low / previous-day low breakdown. ATR stop
    from 7-bar extreme; target at RR multiple of risk. Crypto runs 24/7
    (``mktAlwaysOn``). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; daily
    PDH/PDL via ``1-DAY-LAST-EXTERNAL`` subscription.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The entry-time ATR stop is the loss exit; bracket exits
    latch (cancel open orders, keep closing reduce-only) until actually flat with
    nothing pending, and an open position without bracket state (for example after a
    restart) is closed through the same latch rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: OrbPdhRsiVolBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._vol_avg = SimpleMovingAverage(int(config.volume_avg_length))
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._prev_close: float | None = None
        self._prev_orb_high: float | None = None
        self._prev_orb_low: float | None = None
        self._prev_pdh: float | None = None
        self._prev_pdl: float | None = None
        self._orb_high: float | None = None
        self._orb_low: float | None = None
        self._in_session_prev = False
        self._pdh: float | None = None
        self._pdl: float | None = None
        self._last_daily_high: float | None = None
        self._last_daily_low: float | None = None
        self._stop_price = 0.0
        self._target_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.daily_bar_type:
                self._on_daily_bar(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.daily_bar_type:
            self._on_daily_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update_orb_session(bar)
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending or (in_position and self._bracket_hit(close, is_long=is_long)):
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals

        if long_sig and not is_long:
            side = OrderSide.BUY
            stop = min(self._lows) - float(self._atr.value) * float(self.config.stop_atr_mult)
            target = close + (close - stop) * float(self.config.rr_ratio)
        elif short_sig and not is_short:
            side = OrderSide.SELL
            stop = max(self._highs) + float(self._atr.value) * float(self.config.stop_atr_mult)
            target = close - (stop - close) * float(self.config.rr_ratio)
        else:
            return
        self._stop_price = stop
        self._target_price = target
        if in_position:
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

    def _bracket_hit(self, close: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._target_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            return close >= self._target_price or close <= self._stop_price
        return close <= self._target_price or close >= self._stop_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._target_price = 0.0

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

    def _on_daily_bar(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._last_daily_high is not None:
            self._pdh = self._last_daily_high
            self._pdl = self._last_daily_low
        self._last_daily_high = high
        self._last_daily_low = low

    def _in_orb_session(self, ts_event: int) -> bool:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        start_minutes = int(self.config.orb_session_start_hour) * 60 + int(
            self.config.orb_session_start_minute
        )
        end_minutes = int(self.config.orb_session_end_hour) * 60 + int(
            self.config.orb_session_end_minute
        )
        bar_minutes = dt.hour * 60 + dt.minute
        return start_minutes <= bar_minutes < end_minutes

    def _update_orb_session(self, bar: Bar) -> None:
        in_session = self._in_orb_session(bar.ts_event)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_first = in_session and not self._in_session_prev
        if is_first:
            self._orb_high = high
            self._orb_low = low
        elif in_session:
            if self._orb_high is not None:
                self._orb_high = max(self._orb_high, high)
            if self._orb_low is not None:
                self._orb_low = min(self._orb_low, low)
        self._in_session_prev = in_session

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        volume = bar.volume.as_double()
        self._lows.append(l)
        self._highs.append(h)
        self._rsi.update_raw(c)
        self._atr.update_raw(h, l, c)
        self._vol_avg.update_raw(volume)
        if not self._rsi.initialized or not self._atr.initialized or not self._vol_avg.initialized:
            return None
        if len(self._lows) < int(self.config.stop_lookback):
            return None
        if not trade:
            return None

        prev_close = self._prev_close
        prev_orb_high = self._prev_orb_high
        prev_orb_low = self._prev_orb_low
        prev_pdh = self._prev_pdh
        prev_pdl = self._prev_pdl
        self._prev_close = c
        self._prev_orb_high = self._orb_high
        self._prev_orb_low = self._orb_low
        self._prev_pdh = self._pdh
        self._prev_pdl = self._pdl

        green = c > o
        red = c < o
        vol_ok = volume > float(self._vol_avg.value) * float(self.config.volume_threshold_mult)
        rsi_long = float(self._rsi.value) * 100.0 > float(self.config.rsi_bullish)
        rsi_short = float(self._rsi.value) * 100.0 < float(self.config.rsi_bearish)
        if self.config.ignore_momentum_volume:
            momentum_long = momentum_short = vol_ok = True
        else:
            momentum_long = rsi_long and vol_ok
            momentum_short = rsi_short and vol_ok

        long_break = False
        short_break = False
        orb_high = self._orb_high
        orb_low = self._orb_low
        pdh = self._pdh
        pdl = self._pdl
        if prev_close is not None:
            if prev_orb_high is not None and orb_high is not None:
                long_break = long_break or _crossed_over(prev_close, prev_orb_high, c, orb_high)
            if prev_pdh is not None and pdh is not None:
                long_break = long_break or _crossed_over(prev_close, prev_pdh, c, pdh)
            if prev_orb_low is not None and orb_low is not None:
                short_break = short_break or _crossed_under(prev_close, prev_orb_low, c, orb_low)
            if prev_pdl is not None and pdl is not None:
                short_break = short_break or _crossed_under(prev_close, prev_pdl, c, pdl)

        long_sig = long_break and green and momentum_long
        short_sig = short_break and red and momentum_short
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_brackets()
        self._lows.clear()
        self._highs.clear()
        self._prev_close = None
        self._prev_orb_high = None
        self._prev_orb_low = None
        self._prev_pdh = None
        self._prev_pdl = None
        self._orb_high = None
        self._orb_low = None
        self._in_session_prev = False

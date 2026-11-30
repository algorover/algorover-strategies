from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-dual-rising-htf-zone-vol-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return
            self.value = sum(self._pending) / self._length
            return
        self.value = ((self._length - 1) * self.value + tr) / self._length


class EmaDualRisingHtfZoneVolBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zone_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    ema9_length: PositiveInt = 9
    ema15_length: PositiveInt = 15
    zone_lookback: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_mult: PositiveFloat = 1.5
    risk_reward: PositiveFloat = 1.2
    vol_fast_length: PositiveInt = 20
    vol_slow_length: PositiveInt = 50
    rising_bars: PositiveInt = 3
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaDualRisingHtfZoneVolBracketFlip(Strategy):
    """Dual rising EMAs with HTF supply/demand zones and volume filter.

    FMZ index 5736 (Advanced-Multi-Trend-Confirmation-EMA-Supply-Demand-Zone-Dynamic-Scalping-Strategy.md).
    Long when EMA9 and EMA15 rise for three bars, close is above the 15-minute lowest-low
    zone, and fast volume SMA exceeds slow; short mirrors below the supply zone. Brackets
    at entry use 1.5×ATR stop and 1.2× risk-reward. Chart ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; Pine ``request.security(..., \"15\", ...)`` →
    ``15-MINUTE-LAST-EXTERNAL`` zone feed.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. Brackets are recorded only when an entry is submitted; when none is
    recorded (e.g. after a restart) they are rebuilt from the actual average entry price
    (``avg_px_open``) and the current ATR, or the position is closed if ATR is not ready.
    A stop hit cancels open orders and latches reduce-only closing until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket rebuild from the actual fill and exit latch.
    """

    def __init__(self, config: EmaDualRisingHtfZoneVolBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.ema9_length >= config.ema15_length:
            raise ValueError("ema9_length must be less than ema15_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.zone_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.zone_bar_spec}",
        )
        self._ema9 = ExponentialMovingAverage(int(config.ema9_length))
        self._ema15 = ExponentialMovingAverage(int(config.ema15_length))
        self._vol_fast = SimpleMovingAverage(int(config.vol_fast_length))
        self._vol_slow = SimpleMovingAverage(int(config.vol_slow_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._ema9_hist: deque[float] = deque(maxlen=int(config.rising_bars) + 1)
        self._ema15_hist: deque[float] = deque(maxlen=int(config.rising_bars) + 1)
        zone_len = int(config.zone_lookback)
        self._zone_highs: deque[float] = deque(maxlen=zone_len)
        self._zone_lows: deque[float] = deque(maxlen=zone_len)
        self._supply_zone = 0.0
        self._demand_zone = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        self.request_bars(self.zone_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.zone_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.zone_bar_type:
                self._update_zone(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.zone_bar_type:
            self._update_zone(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if (is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price) or (
            is_short and self._take_profit_price > 0.0 and low <= self._take_profit_price
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            return
        if self._has_pending():
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if not self._enter(side, price):
            return
        self._set_brackets(side, price)

    def _set_brackets(self, side: OrderSide, price: float) -> bool:
        atr = float(self._atr.value or 0.0)
        mult = float(self.config.atr_mult)
        rr = float(self.config.risk_reward)
        if side == OrderSide.BUY:
            self._stop_price = price - atr * mult
            self._take_profit_price = price + atr * mult * rr
        else:
            self._stop_price = price + atr * mult
            self._take_profit_price = price - atr * mult * rr
        return atr > 0.0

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
        self._reset_brackets()
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_price <= 0.0:
            # No recorded bracket (e.g. restart): rebuild it from the actual fill and ATR.
            side = OrderSide.BUY if is_long else OrderSide.SELL
            if not self._set_brackets(side, entry):
                self._reset_brackets()
                return True
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _update_zone(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._zone_highs.append(high)
        self._zone_lows.append(low)
        if len(self._zone_highs) >= int(self.config.zone_lookback):
            self._supply_zone = max(self._zone_highs)
            self._demand_zone = min(self._zone_lows)

    def _is_rising(self, hist: deque[float]) -> bool:
        need = int(self.config.rising_bars)
        if len(hist) < need + 1:
            return False
        values = list(hist)
        for i in range(need):
            if values[-(i + 1)] <= values[-(i + 2)]:
                return False
        return True

    def _is_falling(self, hist: deque[float]) -> bool:
        need = int(self.config.rising_bars)
        if len(hist) < need + 1:
            return False
        values = list(hist)
        for i in range(need):
            if values[-(i + 1)] >= values[-(i + 2)]:
                return False
        return True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._ema9.update_raw(close)
        self._ema15.update_raw(close)
        self._vol_fast.update_raw(volume)
        self._vol_slow.update_raw(volume)
        self._atr.update(high, low, close)
        if self._ema9.initialized and self._ema15.initialized:
            self._ema9_hist.append(float(self._ema9.value))
            self._ema15_hist.append(float(self._ema15.value))
        ready = (
            self._ema9.initialized
            and self._ema15.initialized
            and self._vol_fast.initialized
            and self._vol_slow.initialized
            and self._atr.initialized
            and self._supply_zone > 0.0
            and self._demand_zone > 0.0
        )
        if not ready:
            return False, False
        vol_ok = float(self._vol_fast.value) > float(self._vol_slow.value)
        long_sig = (
            self._is_rising(self._ema9_hist)
            and self._is_rising(self._ema15_hist)
            and close > self._demand_zone
            and vol_ok
        )
        short_sig = (
            self._is_falling(self._ema9_hist)
            and self._is_falling(self._ema15_hist)
            and close < self._supply_zone
            and vol_ok
        )
        if not trade:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self.unsubscribe_bars(self.zone_bar_type)

    def on_reset(self) -> None:
        self._ema9.reset()
        self._ema15.reset()
        self._vol_fast.reset()
        self._vol_slow.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._ema9_hist.clear()
        self._ema15_hist.clear()
        self._zone_highs.clear()
        self._zone_lows.clear()
        self._supply_zone = 0.0
        self._demand_zone = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

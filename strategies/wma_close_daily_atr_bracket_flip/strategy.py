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

STRATEGY_SLUG = "wma-close-daily-atr-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update_raw(self, value: float) -> float:
        self._values.append(value)
        weights = range(1, len(self._values) + 1)
        return sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)


class WmaCloseDailyAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ma_length: PositiveInt = 28
    atr_length: PositiveInt = 14
    atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WmaCloseDailyAtrBracketFlip(Strategy):
    """Close versus WMA cross with daily ATR bracket exits.

    FMZ index 4521 (常用移动平均线交叉策略Moving-Average-Crossover-Strategy.md).
    Pine: ``crossover(close, wma(close, 28))`` long / ``crossunder`` short; ``range``
    is ``2 * security(..., \"D\", atr(14))`` at the cross; exits at ``ep +/- range``
    and breakeven stop after extension hit. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``; daily ATR feed ``1-DAY-LAST-EXTERNAL``. Pine calendar
    ``window()`` filter omitted for perpetual crypto.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry to ``on_position_closed`` once flat with nothing
    pending. A stop hit latches (cancel open orders, keep closing) until flat. After a
    restart the ATR stop band is rebuilt from the actual average fill and the current
    daily ATR; without a strategy position record or a ready ATR the position is closed
    through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart guard.
    """

    def __init__(self, config: WmaCloseDailyAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._wma = _WeightedMovingAverage(int(config.ma_length))
        self._daily_atr = AverageTrueRange(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._extension_price = 0.0
        self._breakeven_armed = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)
        elif data.bar_type == self.daily_bar_type:
            self._advance_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = False
        if in_position:
            if self._entry_price <= 0.0:
                # Restart: rebuild the ATR stop band from the actual average fill.
                entry = self._recorded_entry()
                band = self._band()
                if entry is None or band is None:
                    exit_now = True
                else:
                    self._set_brackets(long=is_long, entry=entry, band=band)
            exit_now = exit_now or self._bracket_hit(high=high, low=low, is_long=is_long)

        long_sig, short_sig = self._advance_signal(bar, trade=True)
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        atr = float(self._daily_atr.value) if self._daily_atr.initialized else None
        if atr is None or atr <= 0.0:
            return

        close = bar.close.as_double()
        band = atr * float(self.config.atr_mult)

        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, band)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, band)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, band = self._deferred_entry
        self._deferred_entry = None
        self._clear_brackets()
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, band)

    def _band(self) -> float | None:
        if not self._daily_atr.initialized:
            return None
        atr = float(self._daily_atr.value)
        return atr * float(self.config.atr_mult) if atr > 0.0 else None

    def _recorded_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False


    def _advance_daily(self, bar: Bar) -> None:
        self._daily_atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        ma = float(self._wma.update_raw(close))
        if not self._wma.initialized:
            self._prev_close = close
            return False, False
        long_sig = short_sig = False
        if trade and self._prev_close is not None and self._prev_ma is not None:
            long_sig = self._prev_close <= self._prev_ma and close > ma
            short_sig = self._prev_close >= self._prev_ma and close < ma

        self._prev_close = close
        self._prev_ma = ma
        return long_sig, short_sig

    def _set_brackets(self, *, long: bool, entry: float, band: float) -> None:
        self._entry_price = entry
        self._breakeven_armed = False
        if long:
            self._stop_price = entry - band
            self._extension_price = entry + band
        else:
            self._stop_price = entry + band
            self._extension_price = entry - band

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        if is_long:
            if not self._breakeven_armed and high > self._extension_price:
                self._stop_price = self._entry_price
                self._breakeven_armed = True
            return low <= self._stop_price
        if not self._breakeven_armed and low < self._extension_price:
            self._stop_price = self._entry_price
            self._breakeven_armed = True
        return high >= self._stop_price

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._extension_price = 0.0
        self._breakeven_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, band: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._set_brackets(long=side == OrderSide.BUY, entry=price, band=band)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._wma = _WeightedMovingAverage(int(self.config.ma_length))
        self._daily_atr.reset()
        self._prev_close = None
        self._prev_ma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None

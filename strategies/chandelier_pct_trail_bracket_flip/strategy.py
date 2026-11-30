from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _CeSignal:
    buy: bool
    sell: bool


class _ChandelierExit:
    def __init__(self, *, atr_period: int, atr_multiplier: float, use_close: bool) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_close = use_close
        self._highs: deque[float] = deque(maxlen=atr_period)
        self._lows: deque[float] = deque(maxlen=atr_period)
        self._closes: deque[float] = deque(maxlen=atr_period)
        self._true_ranges: list[float] = []
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1

    def update(self, *, high: float, low: float, close: float) -> _CeSignal:
        true_range = self._true_range(high=high, low=low)
        self._update_atr(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        buy = sell = False
        if self._atr is not None and len(self._closes) == self.atr_period:
            atr_distance = self.atr_multiplier * self._atr
            highest = max(self._closes) if self.use_close else max(self._highs)
            lowest = min(self._closes) if self.use_close else min(self._lows)
            raw_long_stop = highest - atr_distance
            raw_short_stop = lowest + atr_distance
            previous_long_stop = (
                self._long_stop if self._long_stop is not None else raw_long_stop
            )
            previous_short_stop = (
                self._short_stop if self._short_stop is not None else raw_short_stop
            )
            long_stop = raw_long_stop
            short_stop = raw_short_stop
            if self._previous_close is not None and self._previous_close > previous_long_stop:
                long_stop = max(raw_long_stop, previous_long_stop)
            if self._previous_close is not None and self._previous_close < previous_short_stop:
                short_stop = min(raw_short_stop, previous_short_stop)

            previous_direction = self._direction
            if close > previous_short_stop:
                self._direction = 1
            elif close < previous_long_stop:
                self._direction = -1
            buy = self._direction == 1 and previous_direction == -1
            sell = self._direction == -1 and previous_direction == 1
            self._long_stop = long_stop
            self._short_stop = short_stop

        self._previous_close = close
        return _CeSignal(buy=buy, sell=sell)

    def _true_range(self, *, high: float, low: float) -> float:
        if self._previous_close is None:
            return high - low
        return max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )

    def _update_atr(self, true_range: float) -> None:
        if self._atr is not None:
            self._atr = (self._atr * (self.atr_period - 1) + true_range) / self.atr_period
            return
        self._true_ranges.append(true_range)
        if len(self._true_ranges) == self.atr_period:
            self._atr = sum(self._true_ranges) / self.atr_period

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._atr = None
        self._long_stop = None
        self._short_stop = None
        self._direction = 1


class ChandelierPctTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 22
    atr_multiplier: PositiveFloat = 3.0
    use_close: bool = True
    long_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 20.0
    trailing_start_pct: PositiveFloat = 10.0
    trailing_giveback_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0



class ChandelierPctTrailBracketFlip(Strategy):
    """Chandelier Exit flip with percent stop, target, and trailing giveback.

    FMZ index 4881 (Isolation-Band-Oscillation-Tracking-Strategy.md). Executable Pine
    uses Chandelier direction flips for entries and adds manual percent stop/take-profit
    and trailing giveback exits on open positions. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine cash sizing.
  Review 2026-08-20: short bracket exits use close for stop/trailing and low for take
    profit, matching Pine ``s_diffLoPriceRatio`` / ``s_diffHiPriceRatio``.
    """

    def __init__(self, config: ChandelierPctTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ce = _ChandelierExit(
            atr_period=int(config.atr_period),
            atr_multiplier=float(config.atr_multiplier),
            use_close=config.use_close,
        )
        self._entry_price = 0.0
        self._pos_peak_hi_pct = 0.0
        self._pos_peak_lo_pct = 0.0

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar=bar, trade=True)
        if signal is None or self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._long_exit_hit(high, low, close):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if is_short and self._short_exit_hit(high, low, close):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if signal.buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif signal.sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self.config.long_short and not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, *, bar: Bar, trade: bool) -> _CeSignal | None:
        signal = self._ce.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not trade:
            return None
        if self._ce._atr is None:
            return None
        return signal

    def _long_exit_hit(self, high: float, low: float, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        entry = self._entry_price
        hi_pct = (high - entry) / entry * 100.0
        lo_pct = (close - entry) / entry * 100.0
        self._pos_peak_hi_pct = max(self._pos_peak_hi_pct, hi_pct)
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        ts_start = float(self.config.trailing_start_pct)
        ts_give = float(self.config.trailing_giveback_pct)
        if lo_pct < -sl:
            return True
        if hi_pct > tp:
            return True
        if self._pos_peak_hi_pct > ts_start and (self._pos_peak_hi_pct - hi_pct) > ts_give:
            return True
        return False

    def _short_exit_hit(self, high: float, low: float, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        entry = self._entry_price
        low_profit_pct = (low - entry) / entry * 100.0
        close_pct = (close - entry) / entry * 100.0
        prev_peak_close = self._pos_peak_lo_pct
        self._pos_peak_lo_pct = min(self._pos_peak_lo_pct, close_pct)
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        ts_start = float(self.config.trailing_start_pct)
        ts_give = float(self.config.trailing_giveback_pct)
        if close_pct > sl:
            return True
        if low_profit_pct < -tp:
            return True
        peak_down = -prev_peak_close
        current_down = -close_pct
        if peak_down > ts_start and (peak_down - current_down) > ts_give:
            return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        self._pos_peak_hi_pct = 0.0
        self._pos_peak_lo_pct = 0.0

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
                strategy_slug="chandelier-pct-trail-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chandelier-pct-trail-bracket-flip", instrument_id=str(self.config.instrument_id),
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

    def on_reset(self) -> None:
        self._ce.reset()
        self._entry_price = 0.0
        self._pos_peak_hi_pct = 0.0
        self._pos_peak_lo_pct = 0.0

        return True

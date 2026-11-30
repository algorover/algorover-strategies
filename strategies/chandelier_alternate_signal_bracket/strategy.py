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
class _ChandelierSignal:
    long_active: bool
    short_active: bool
    atr: float | None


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

    def update(self, *, high: float, low: float, close: float) -> _ChandelierSignal:
        true_range = self._true_range(high=high, low=low)
        self._update_atr(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        long_active = False
        short_active = False
        if self._atr is not None:
            atr_distance = self.atr_multiplier * self._atr
            highest = max(self._closes) if self.use_close else max(self._highs)
            lowest = min(self._closes) if self.use_close else min(self._lows)
            raw_long_stop = highest - atr_distance
            raw_short_stop = lowest + atr_distance
            previous_long_stop = self._long_stop if self._long_stop is not None else raw_long_stop
            previous_short_stop = self._short_stop if self._short_stop is not None else raw_short_stop

            long_stop = raw_long_stop
            short_stop = raw_short_stop
            if self._previous_close is not None and self._previous_close > previous_long_stop:
                long_stop = max(raw_long_stop, previous_long_stop)
            if self._previous_close is not None and self._previous_close < previous_short_stop:
                short_stop = min(raw_short_stop, previous_short_stop)

            if close > previous_short_stop:
                self._direction = 1
            elif close < previous_long_stop:
                self._direction = -1
            long_active = self._direction == 1
            short_active = self._direction == -1
            self._long_stop = long_stop
            self._short_stop = short_stop

        self._previous_close = close
        return _ChandelierSignal(
            long_active=long_active,
            short_active=short_active,
            atr=self._atr,
        )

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


class ChandelierAlternateSignalBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ce_atr_period: PositiveInt = 22
    ce_atr_multiplier: PositiveFloat = 3.0
    ce_use_close: bool = True
    signal_expiry: PositiveInt = 3
    alternate_signal: bool = True
    take_profit_pct: PositiveFloat = 0.002
    stop_loss_pct: PositiveFloat = 0.0012
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0



class ChandelierAlternateSignalBracket(Strategy):
    """Chandelier Exit with alternate-signal gate and percent brackets.

    FMZ index 4248 (Multi-Technical-Indicator-Gold-Real-Time-Movement-Detection-and-
    Risk-Management-Strategy.md). Leading Chandelier Exit (optional filters default off).
    ``alternatesignal`` requires prior opposite ``CondIni``; signal-expiry limits streak
    length. Entry brackets from Pine gold pips converted to percent (50/30 pips ×0.1 on
    ~2500 reference → 0.2%/0.12%). Heikin Ashi omitted — regular OHLC. Source backtest
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (title 1m gold is narrative only).
    ``notional_fraction`` replaces Pine default qty.
    """

    def __init__(self, config: ChandelierAlternateSignalBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ce = _ChandelierExit(
            atr_period=int(config.ce_atr_period),
            atr_multiplier=float(config.ce_atr_multiplier),
            use_close=config.ce_use_close,
        )
        self._cond_ini = 0
        self._leading_long_streak = 0
        self._leading_short_streak = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if self._stop_price > 0.0 and low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_long = False
            elif self._take_profit_price > 0.0 and high >= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_long = False
        elif is_short:
            if self._stop_price > 0.0 and high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_short = False
            elif self._take_profit_price > 0.0 and low <= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_short = False

        if signals is None or self._has_pending():
            return

        if signals["long_entry"] and self.config.allow_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            tp_pct = float(self.config.take_profit_pct)
            sl_pct = float(self.config.stop_loss_pct)
            self._take_profit_price = close * (1.0 + tp_pct)
            self._stop_price = close * (1.0 - sl_pct)
            self._enter(OrderSide.BUY, close)
        elif signals["short_entry"] and self.config.allow_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            tp_pct = float(self.config.take_profit_pct)
            sl_pct = float(self.config.stop_loss_pct)
            self._take_profit_price = close * (1.0 - tp_pct)
            self._stop_price = close * (1.0 + sl_pct)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        signal = self._ce.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if signal.atr is None:
            return None

        if signal.long_active:
            self._leading_long_streak += 1
        else:
            self._leading_long_streak = 0
        if signal.short_active:
            self._leading_short_streak += 1
        else:
            self._leading_short_streak = 0

        long_with_expiry = signal.long_active and self._leading_long_streak <= int(
            self.config.signal_expiry
        )
        short_with_expiry = signal.short_active and self._leading_short_streak <= int(
            self.config.signal_expiry
        )

        prev_cond = self._cond_ini
        if self.config.alternate_signal:
            long_entry = long_with_expiry and prev_cond == -1
            short_entry = short_with_expiry and prev_cond == 1
        else:
            long_entry = long_with_expiry
            short_entry = short_with_expiry

        if long_with_expiry:
            self._cond_ini = 1
        elif short_with_expiry:
            self._cond_ini = -1

        if not trade:
            return None
        return {"long_entry": long_entry, "short_entry": short_entry}

    def _reset_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
                strategy_slug="chandelier-alternate-signal-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chandelier-alternate-signal-bracket", instrument_id=str(self.config.instrument_id),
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
        self._cond_ini = 0
        self._leading_long_streak = 0
        self._leading_short_streak = 0
        self._reset_bracket()

        return True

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "patient-ema-cci-supertrend-bracket"


class _WickSuperTrend:
    """Pine v4 Patient Trendfollower SuperTrend (ATR 55, mult 5, wicks=True)."""

    def __init__(self, atr_period: int, multiplier: float, *, wicks: bool = True) -> None:
        self._atr_period = atr_period
        self._multiplier = multiplier
        self._wicks = wicks
        self._pending_tr: list[float] = []
        self._atr: float | None = None
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> bool:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        if self._atr is None:
            self._pending_tr.append(tr)
            if len(self._pending_tr) < self._atr_period:
                self._prev_close = close
                self._prev_low = low
                self._prev_high = high
                return False
            self._atr = sum(self._pending_tr) / self._atr_period
        else:
            self._atr = ((self._atr_period - 1) * self._atr + tr) / self._atr_period

        band = self._multiplier * self._atr
        hl2 = (high + low) / 2.0
        raw_long = hl2 - band
        raw_short = hl2 + band
        long_prev = self.long_stop if self.long_stop is not None else raw_long
        short_prev = self.short_stop if self.short_stop is not None else raw_short
        ref_low = self._prev_low if self._wicks and self._prev_low is not None else self._prev_close
        ref_high = self._prev_high if self._wicks and self._prev_high is not None else self._prev_close
        if ref_low is not None and ref_low > long_prev:
            self.long_stop = max(raw_long, long_prev)
        else:
            self.long_stop = raw_long
        if ref_high is not None and ref_high < short_prev:
            self.short_stop = min(raw_short, short_prev)
        else:
            self.short_stop = raw_short

        flip_high = high if self._wicks else close
        flip_low = low if self._wicks else close
        if self.direction == -1 and flip_high > short_prev:
            self.direction = 1
        elif self.direction == 1 and flip_low < long_prev:
            self.direction = -1

        self._prev_close = close
        self._prev_low = low
        self._prev_high = high
        return True

    def reset(self) -> None:
        self.__init__(self._atr_period, self._multiplier, wicks=self._wicks)


class PatientEmaCciSupertrendBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 21
    long_ema_period: PositiveInt = 55
    cci_period: PositiveInt = 20
    cci_oversold: float = -100.0
    cci_oversold2: float = -140.0
    cci_overbought: float = 100.0
    cci_overbought2: float = 140.0
    supertrend_atr_period: PositiveInt = 55
    supertrend_multiplier: PositiveFloat = 5.0
    spread: float = 0.0002
    take_profit_pct: PositiveFloat = 0.04
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PatientEmaCciSupertrendBracket(Strategy):
    """EMA trend + CCI zone entries with SuperTrend stop and percent take-profit.

    FMZ index 5200 (Patient-Trend-Following-Strategy.md). Level-1 CCI zones only
    (degree=true, degree2/3=false). Long when EMA21>EMA55, SuperTrend dir=1, and
    CCI in (-140,-100]; short mirror with CCI in [100,140). Stop at SuperTrend
    minus spread at entry; take-profit from Pine ``profit=400`` pips converted to
    ``take_profit_pct=0.04`` (forex 400-pip semantics). Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). Entries open only when flat with nothing pending, and brackets
    are armed only for a submitted entry. The entry-fixed SuperTrend stop is the loss exit;
    stop and take-profit hits latch reduce-only closes until flat with nothing pending.
    After a restart without bracket state the entry SuperTrend level is unknown, so the
    position is closed; a net position without a strategy position record is also closed.
    """

    def __init__(self, config: PatientEmaCciSupertrendBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.supertrend_multiplier < 0.01:
            raise ValueError("supertrend_multiplier must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_period))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_period))
        self._closes: deque[float] = deque(maxlen=int(config.cci_period))
        self._supertrend = _WickSuperTrend(
            int(config.supertrend_atr_period),
            float(config.supertrend_multiplier),
            wicks=True,
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and not self._exit_pending and self._exit_hit(
            high, low, is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            self._stop_price = 0.0
            self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        if is_long or is_short:
            return

        close = bar.close.as_double()
        if signals["long"] and self.config.allow_long:
            if self._enter(OrderSide.BUY, close):
                self._arm_brackets(close, long=True, stop=signals["long_stop"])
        elif signals["short"] and self.config.allow_short:
            if self._enter(OrderSide.SELL, close):
                self._arm_brackets(close, long=False, stop=signals["short_stop"])

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: the entry SuperTrend level is unknown, so close.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        self._closes.append(close)
        st_ready = self._supertrend.update(high, low, close)
        if not st_ready or not self._short_ema.initialized or not self._long_ema.initialized:
            return None
        if len(self._closes) < int(self.config.cci_period):
            return None

        window = list(self._closes)
        mean = sum(window) / len(window)
        dev = (sum((value - mean) ** 2 for value in window) / len(window)) ** 0.5
        cci = (close - mean) / (0.015 * dev) if dev else 0.0

        short_ema = float(self._short_ema.value)
        long_ema = float(self._long_ema.value)
        direction = self._supertrend.direction
        uptrend = short_ema > long_ema and direction == 1
        downtrend = short_ema < long_ema and direction == -1
        oversold = cci <= float(self.config.cci_oversold) and cci > float(self.config.cci_oversold2)
        overbought = cci >= float(self.config.cci_overbought) and cci < float(self.config.cci_overbought2)

        if not trade:
            return None

        long_stop = (self._supertrend.long_stop or close) - float(self.config.spread)
        short_stop = (self._supertrend.short_stop or close) + float(self.config.spread)
        return {
            "long": uptrend and oversold,
            "short": downtrend and overbought,
            "long_stop": long_stop,
            "short_stop": short_stop,
        }

    def _arm_brackets(self, price: float, *, long: bool, stop: float) -> None:
        tp = float(self.config.take_profit_pct)
        if long:
            self._take_profit_price = price * (1.0 + tp)
            self._stop_price = stop
        else:
            self._take_profit_price = price * (1.0 - tp)
            self._stop_price = stop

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._closes.clear()
        self._supertrend.reset()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

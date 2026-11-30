from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CciDmiMacdHybridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric inputs and fixed Pine defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    cci_period: PositiveInt = 14
    overbought_level: float = 100.0
    oversold_level: float = -100.0
    dmi_period: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    macd_fast_period: PositiveInt = 24
    macd_slow_period: PositiveInt = 52
    macd_signal_period: PositiveInt = 9
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class CciDmiMacdHybrid(Strategy):
    """CCI crossover entries confirmed by DMI and MACD on hourly closes.

    The Pine source enters long above the oversold threshold and short below
    the overbought threshold. Each side exits only at the opposite CCI extreme.
    Opposite entries reverse an existing position under netting semantics.
    """

    def __init__(self, config: CciDmiMacdHybridConfig) -> None:
        super().__init__(config)
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cci_closes: deque[float] = deque(maxlen=config.cci_period)
        self._previous_close: float | None = None
        self._previous_cci: float | None = None
        self._smoothed_tr = 0.0
        self._smoothed_plus_dm = 0.0
        self._smoothed_minus_dm = 0.0
        self._dmi_samples = 0
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_entry, short_entry, long_exit, short_exit = self._advance(bar)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
            return
        if short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)
            return
        if (is_long and long_exit) or (is_short and short_exit):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        previous_cci = self._previous_cci
        cci = self._update_cci(bar)
        di_plus, di_minus = self._update_dmi(bar)
        macd, signal = self._update_macd(bar.close.as_double())
        self._previous_cci = cci
        if None in (previous_cci, cci, di_plus, di_minus, macd, signal):
            return False, False, False, False
        crossed_above_oversold = previous_cci <= self.config.oversold_level < cci
        crossed_below_overbought = previous_cci >= self.config.overbought_level > cci
        crossed_above_overbought = previous_cci <= self.config.overbought_level < cci
        crossed_below_oversold = previous_cci >= self.config.oversold_level > cci
        return (
            crossed_above_oversold and di_plus > di_minus and macd > signal,
            crossed_below_overbought and di_minus > di_plus and macd < signal,
            crossed_above_overbought,
            crossed_below_oversold,
        )

    def _update_cci(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        self._cci_closes.append(close)
        if len(self._cci_closes) < self.config.cci_period:
            return None
        mean = sum(self._cci_closes) / len(self._cci_closes)
        deviation = sum(abs(value - mean) for value in self._cci_closes) / len(
            self._cci_closes
        )
        return 0.0 if deviation == 0.0 else (close - mean) / (0.015 * deviation)

    def _update_dmi(self, bar: Bar) -> tuple[float | None, float | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._previous_close is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return None, None
        up = high - self._previous_high
        down = self._previous_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - self._previous_close), abs(low - self._previous_close))
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        period = self.config.dmi_period
        if self._dmi_samples < period:
            self._smoothed_tr += true_range
            self._smoothed_plus_dm += plus_dm
            self._smoothed_minus_dm += minus_dm
            self._dmi_samples += 1
        else:
            self._smoothed_tr += true_range - self._smoothed_tr / period
            self._smoothed_plus_dm += plus_dm - self._smoothed_plus_dm / period
            self._smoothed_minus_dm += minus_dm - self._smoothed_minus_dm / period
        if self._dmi_samples < period or self._smoothed_tr == 0.0:
            return None, None
        return (
            100.0 * self._smoothed_plus_dm / self._smoothed_tr,
            100.0 * self._smoothed_minus_dm / self._smoothed_tr,
        )

    def _update_macd(self, close: float) -> tuple[float | None, float | None]:
        self._fast_ema = self._ema(self._fast_ema, close, self.config.macd_fast_period)
        self._slow_ema = self._ema(self._slow_ema, close, self.config.macd_slow_period)
        macd = self._fast_ema - self._slow_ema
        self._signal_ema = self._ema(self._signal_ema, macd, self.config.macd_signal_period)
        return macd, self._signal_ema

    @staticmethod
    def _ema(previous: float | None, value: float, period: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return previous + alpha * (value - previous)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _managed_quantity(self, price: float):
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
                strategy_slug="cci-dmi-macd-hybrid", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-dmi-macd-hybrid", instrument_id=str(self.config.instrument_id),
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
        self._cci_closes.clear()
        self._previous_close = None
        self._previous_cci = None
        self._smoothed_tr = self._smoothed_plus_dm = self._smoothed_minus_dm = 0.0
        self._dmi_samples = 0
        self._fast_ema = self._slow_ema = self._signal_ema = None

        return True

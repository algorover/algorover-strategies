from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CciRsiKcTrendFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ Pine numeric defaults."""

    instrument_id: InstrumentId
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    bar_type: BarType
    ma_type: str = "OFF"
    trend_filter_method: str = "OFF"
    ma_length: PositiveInt = 14
    kc_length: PositiveInt = 30
    kc_multiplier: float = 0.7
    cci_length: PositiveInt = 5
    cci_overbought: float = 75.0
    cci_oversold: float = -75.0
    rsi_period: PositiveInt = 30
    rsi_overbought: float = 60.0
    rsi_oversold: float = 60.0
    volume_multiplier: float = 0.0
    order_notional: PositiveFloat = 50000.0
    initial_capital: float = 10000.0
    leverage: float = 1.0
    order_fraction: float = 1.0
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 5


class CciRsiKcTrendFilter(Strategy):
    """CCI, RSI, and Keltner mean-reversion entries with a trend filter.

    Signals use completed two-hour bars. Orders are submitted after the signal
    bar, matching Pine strategy market-order processing on the following bar.
    The source has no price stop or take-profit; CCI crossing zero is the only
    position exit.
    """

    _MA_TYPES = {"OFF", "SMA", "EMA", "SMMA", "CMA", "TMA"}
    _FILTER_METHODS = {"OFF", "Normal", "Reversed"}

    def __init__(self, config: CciRsiKcTrendFilterConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.ma_type not in self._MA_TYPES:
            raise ValueError("ma_type is unsupported")
        if config.trend_filter_method not in self._FILTER_METHODS:
            raise ValueError("trend_filter_method is unsupported")
        if config.volume_multiplier < 0.0:
            raise ValueError("volume_multiplier must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(50, config.kc_length + 1, config.cci_length, config.ma_length + 2)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._highs: deque[float] = deque(maxlen=config.kc_length)
        self._lows: deque[float] = deque(maxlen=config.kc_length)
        self._typical_prices: deque[float] = deque(maxlen=config.kc_length)
        self._volumes: deque[float] = deque(maxlen=50)
        self._true_ranges: deque[float] = deque(maxlen=config.kc_length)
        self._rsi_gains: deque[float] = deque(maxlen=config.rsi_period)
        self._rsi_losses: deque[float] = deque(maxlen=config.rsi_period)
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._atr: float | None = None
        self._ema: float | None = None
        self._smma: float | None = None
        self._cma: float | None = None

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
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_entry, short_entry, cci = self._advance(bar)
        if cci is None or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # An opposite entry reverses the net position, as strategy.entry does.
        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
            return
        if short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())
            return
        if (is_long and cci > 0.0) or (is_short and cci < 0.0):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float | None]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        previous_close = self._closes[-1] if self._closes else None
        self._update_rsi(close, previous_close)
        self._update_atr(high, low, previous_close)
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._typical_prices.append((high + low + close) / 3.0)
        self._volumes.append(volume)
        ma_value = self._update_ma(close)

        cci = self._cci()
        rsi = self._rsi()
        if (
            cci is None
            or rsi is None
            or self._atr is None
            or len(self._typical_prices) < self.config.kc_length
            or len(self._volumes) < 50
        ):
            return False, False, cci
        middle = sum(self._typical_prices) / len(self._typical_prices)
        upper = middle + self.config.kc_multiplier * self._atr
        lower = middle - self.config.kc_multiplier * self._atr
        average_volume = sum(self._volumes) / len(self._volumes)
        volume_ok = volume > average_volume * self.config.volume_multiplier
        long_trend, short_trend = self._trend_permissions(close, ma_value)
        long_entry = (
            self.config.allow_long
            and long_trend
            and cci < self.config.cci_oversold
            and low < lower
            and rsi < self.config.rsi_oversold
            and volume_ok
        )
        short_entry = (
            self.config.allow_short
            and short_trend
            and cci > self.config.cci_overbought
            and high > upper
            and rsi > self.config.rsi_overbought
            and volume_ok
        )
        return long_entry, short_entry, cci

    def _update_rsi(self, close: float, previous_close: float | None) -> None:
        if previous_close is None:
            return
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._rsi_gains.append(gain)
            self._rsi_losses.append(loss)
            if len(self._rsi_gains) == self.config.rsi_period:
                self._average_gain = sum(self._rsi_gains) / self.config.rsi_period
                self._average_loss = sum(self._rsi_losses) / self.config.rsi_period
            return
        period = self.config.rsi_period
        self._average_gain = (self._average_gain * (period - 1) + gain) / period
        self._average_loss = (self._average_loss * (period - 1) + loss) / period

    def _rsi(self) -> float | None:
        if self._average_gain is None or self._average_loss is None:
            return None
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _update_atr(self, high: float, low: float, previous_close: float | None) -> None:
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.config.kc_length:
                self._atr = sum(self._true_ranges) / self.config.kc_length
            return
        period = self.config.kc_length
        self._atr = (self._atr * (period - 1) + true_range) / period

    def _cci(self) -> float | None:
        if len(self._closes) < self.config.cci_length:
            return None
        values = list(self._closes)[-self.config.cci_length :]
        mean = sum(values) / len(values)
        deviation = sum(abs(value - mean) for value in values) / len(values)
        return 0.0 if deviation == 0.0 else (values[-1] - mean) / (0.015 * deviation)

    def _update_ma(self, close: float) -> float | None:
        values = list(self._closes)
        length = self.config.ma_length
        if self.config.ma_type == "OFF":
            return None
        if self.config.ma_type == "EMA":
            alpha = 2.0 / (length + 1.0)
            self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
            return self._ema
        if len(values) < length:
            return None
        sma = sum(values[-length:]) / length
        if self.config.ma_type == "SMA":
            return sma
        if self.config.ma_type == "SMMA":
            self._smma = sma if self._smma is None else (self._smma * (length - 1) + close) / length
            return self._smma
        if self.config.ma_type == "CMA":
            self._cma = sma if self._cma is None else (2.0 * sma - self._cma) / 2.0
            return self._cma
        first_length = round(length / 2)
        second_length = first_length + 1
        if len(values) < first_length + second_length - 1:
            return None
        first_smas = [
            sum(values[index - first_length : index]) / first_length
            for index in range(len(values) - second_length + 1, len(values) + 1)
        ]
        return sum(first_smas) / second_length

    def _trend_permissions(self, close: float, ma_value: float | None) -> tuple[bool, bool]:
        method = self.config.trend_filter_method
        if method == "OFF":
            return True, True
        if ma_value is None:
            return False, False
        normal_long = close > ma_value
        return (normal_long, not normal_long) if method == "Normal" else (not normal_long, normal_long)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(
            price,
            strategy_size_multiplier=float(self.config.order_notional)
            / (float(self.config.initial_capital) * float(self.config.leverage) * float(self.config.order_fraction)),
        )
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cci-rsi-kc-trend-filter", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-rsi-kc-trend-filter", instrument_id=str(self.config.instrument_id),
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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._typical_prices.clear()
        self._volumes.clear()
        self._true_ranges.clear()
        self._rsi_gains.clear()
        self._rsi_losses.clear()
        self._average_gain = self._average_loss = self._atr = None
        self._ema = self._smma = self._cma = None

from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class _WilderRma:
    """Pine-compatible Wilder moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _PineAtr:
    """True range smoothed with Pine's Wilder RMA convention."""

    def __init__(self, period: int) -> None:
        self._rma = _WilderRma(period)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        return self._rma.update(true_range)

    @property
    def value(self) -> float | None:
        return self._rma.value


class _PineRsi:
    """RSI using separate Wilder averages for gains and losses."""

    def __init__(self, period: int) -> None:
        self._gains = _WilderRma(period)
        self._losses = _WilderRma(period)
        self._previous_close: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""

    return previous_fast <= previous_slow and fast > slow


def crossunder(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""

    return previous_fast >= previous_slow and fast < slow


def bracket_prices(entry: float, atr: float, multiplier: float, *, long: bool) -> tuple[float, float]:
    """Return stop and take-profit prices using the source's two-to-one reward ratio."""

    distance = atr * multiplier
    if long:
        return entry - distance, entry + distance * 2.0
    return entry + distance, entry - distance * 2.0


class AdaptiveEmaRsiAtrConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.5
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 3


class AdaptiveEmaRsiAtr(Strategy):
    """Trade EMA crosses filtered by RSI with fixed-at-entry ATR brackets.

    The source enters long on a 9/21 EMA crossover when RSI is above the
    oversold threshold, and enters short on the mirrored crossover when RSI is
    below the overbought threshold. An opposite signal reverses the position.
    Stop and take-profit prices are frozen from the signal bar close and ATR.
    """

    def __init__(self, config: AdaptiveEmaRsiAtrConfig) -> None:
        super().__init__(config)
        if int(config.fast_length) >= int(config.slow_length):
            raise ValueError("fast_length must be less than slow_length")
        if not 0.0 <= float(config.rsi_oversold) < float(config.rsi_overbought) <= 100.0:
            raise ValueError("RSI thresholds must be ordered within 0 and 100")
        if float(config.order_fraction) > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_length))
        self._rsi = _PineRsi(int(config.rsi_length))
        self._atr = _PineAtr(int(config.atr_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        instrument_id = self.config.instrument_id
        net_position = self.portfolio.net_position(instrument_id)
        flattened = self._flatten_if_risk_exit(net_position=net_position)
        if (
            not flattened
            and net_position != 0
            and self._bracket_hit(
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                long=net_position > 0,
            )
        ):
            self.close_all_positions(instrument_id, reduce_only=True)
            self._clear_brackets()
            flattened = True

        signal = self._advance(bar)
        if flattened or signal is None or self._has_pending():
            return
        net_position = self.portfolio.net_position(instrument_id)
        close = bar.close.as_double()
        if signal == OrderSide.BUY and net_position <= 0:
            self._set_brackets(entry=close, atr=self._atr_value(), long=True)
            self._enter(OrderSide.BUY, close, reversing=net_position < 0)
        elif signal == OrderSide.SELL and net_position >= 0:
            self._set_brackets(entry=close, atr=self._atr_value(), long=False)
            self._enter(OrderSide.SELL, close, reversing=net_position > 0)

    def _advance(self, bar: Bar) -> OrderSide | None:
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        rsi = self._rsi.update(close)
        atr = self._atr.update(bar.high.as_double(), bar.low.as_double(), close)
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._previous_fast = fast
        self._previous_slow = slow
        if previous_fast is None or previous_slow is None or rsi is None or atr is None:
            return None
        if crossover(previous_fast, previous_slow, fast, slow) and rsi > float(
            self.config.rsi_oversold
        ):
            return OrderSide.BUY
        if crossunder(previous_fast, previous_slow, fast, slow) and rsi < float(
            self.config.rsi_overbought
        ):
            return OrderSide.SELL
        return None

    def _atr_value(self) -> float:
        value = self._atr.value
        if value is None:
            raise RuntimeError("ATR is not initialized")
        return value

    def _set_brackets(self, *, entry: float, atr: float, long: bool) -> None:
        self._stop_price, self._take_profit_price = bracket_prices(
            entry,
            atr,
            float(self.config.atr_multiplier),
            long=long,
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._hold_bars = 0

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _flatten_if_risk_exit(self, *, net_position) -> bool:
        if net_position == 0:
            return False
        self._hold_bars += 1
        if self._hold_bars < int(self.config.max_hold_bars):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_brackets()
        return True

    def _mark_entry(self) -> None:
        self._hold_bars = 0

    def _enter(self, side: OrderSide, price: float, *, reversing: bool) -> None:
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
        self._mark_entry()

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-ema-rsi-atr",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-ema-rsi-atr",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._rsi = _PineRsi(int(self.config.rsi_length))
        self._atr = _PineAtr(int(self.config.atr_length))
        self._previous_fast = None
        self._previous_slow = None
        self._clear_brackets()

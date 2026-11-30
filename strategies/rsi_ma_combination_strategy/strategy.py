from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "rsi-ma-combination-strategy"


def source_signals(
    *,
    close_price: float,
    previous_close: float,
    rsi_value: float,
    short_ma: float,
    previous_short_ma: float,
    long_ma: float,
    previous_long_ma: float,
    rsi_overbought: float,
    show_short_ma: bool,
    show_long_ma: bool,
) -> tuple[bool, bool]:
    """Return the FMZ buy and close decisions for one completed bar."""
    if show_short_ma and show_long_ma:
        buy_signal = rsi_value > rsi_overbought and close_price > short_ma and short_ma > long_ma
        sell_signal = long_ma > short_ma and previous_long_ma <= previous_short_ma
    elif show_short_ma:
        buy_signal = rsi_value > rsi_overbought and close_price > short_ma
        sell_signal = short_ma > close_price and previous_short_ma <= previous_close
    elif show_long_ma:
        buy_signal = rsi_value > rsi_overbought and close_price > long_ma
        sell_signal = long_ma > close_price and previous_long_ma <= previous_close
    else:
        buy_signal = False
        sell_signal = False
    return buy_signal, sell_signal


class _WilderRsi:
    """Calculate Pine-compatible RSI using Wilder's recursive average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.average_gain is not None and self.average_loss is not None

    def update(self, close_price: float) -> None:
        if self.previous is None:
            self.previous = close_price
            return
        change = close_price - self.previous
        self.previous = close_price
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            assert self.average_gain is not None
            assert self.average_loss is not None
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0
        elif self.average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.__init__(self.period)


def _weighted_average(values: deque[float]) -> float:
    """Return a linearly weighted average with the newest value weighted most."""
    denominator = len(values) * (len(values) + 1) / 2
    return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator


class _MovingAverage:
    """Calculate the source-selectable EMA, SMA, WMA, or HMA."""

    def __init__(self, period: int, average_type: str) -> None:
        self.period = period
        self.average_type = average_type
        self.values: deque[float] = deque(maxlen=period)
        self.half_values: deque[float] = deque(maxlen=max(1, period // 2))
        self.hull_values: deque[float] = deque(maxlen=max(1, round(sqrt(period))))
        self.value = 0.0
        self.initialized = False

    def update(self, close_price: float) -> None:
        self.values.append(close_price)
        if self.average_type == "EMA":
            self._update_ema(close_price)
        elif self.average_type == "SMA":
            self._update_sma()
        elif self.average_type == "WMA":
            self._update_wma()
        else:
            self._update_hma(close_price)

    def _update_ema(self, close_price: float) -> None:
        if not self.initialized:
            if len(self.values) < self.period:
                return
            self.value = sum(self.values) / self.period
            self.initialized = True
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * close_price + (1.0 - alpha) * self.value

    def _update_sma(self) -> None:
        if len(self.values) == self.period:
            self.value = sum(self.values) / self.period
            self.initialized = True

    def _update_wma(self) -> None:
        if len(self.values) == self.period:
            self.value = _weighted_average(self.values)
            self.initialized = True

    def _update_hma(self, close_price: float) -> None:
        self.half_values.append(close_price)
        if len(self.values) < self.period or len(self.half_values) < self.half_values.maxlen:
            return
        hull_input = 2.0 * _weighted_average(self.half_values) - _weighted_average(self.values)
        self.hull_values.append(hull_input)
        if len(self.hull_values) == self.hull_values.maxlen:
            self.value = _weighted_average(self.hull_values)
            self.initialized = True

    def reset(self) -> None:
        self.__init__(self.period, self.average_type)


class RsiMaCombinationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 452741 with managed execution sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    ma_type: str = "EMA"
    ma_short_length: PositiveInt = 12
    ma_long_length: PositiveInt = 26
    show_short_ma: bool = True
    show_long_ma: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.011


class RsiMaCombinationStrategy(Strategy):
    """Long-only daily-bar implementation of FMZ strategy 452741.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The fixed 1 SOL ``order_quantity`` target is
      replaced by the shared capital-fraction decision against the Runtime exposure
      snapshot (``order_fraction`` 0.0075065 = 1 SOL x 75.065 median close / 10000).
      Position and pending state come from the portfolio/cache instead of a local fill
      counter; the crossover exit and shutdown close the actual position reduce-only.
      Added ``stop_loss_pct`` from the actual average entry on completed bars with a
      persistent exit latch; a position without a strategy position record (restart) is
      closed through the latch.
    """

    def __init__(self, config: RsiMaCombinationStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ma_type not in {"EMA", "SMA", "HMA", "WMA"}:
            raise ValueError("ma_type must be EMA, SMA, HMA, or WMA")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = _WilderRsi(config.rsi_length)
        self.short_ma = _MovingAverage(config.ma_short_length, config.ma_type)
        self.long_ma = _MovingAverage(config.ma_long_length, config.ma_type)
        self._current_close: float | None = None
        self._previous_close: float | None = None
        self._previous_short_ma: float | None = None
        self._previous_long_ma: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        if sell_signal and in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy_signal and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _signals(self, bar: Bar) -> tuple[bool, bool] | None:
        """Update the indicators and return the source buy/close decisions when ready."""
        self._update_indicators(bar)
        if not self._indicators_ready():
            return None
        assert self._previous_close is not None
        return source_signals(
            close_price=bar.close.as_double(),
            previous_close=self._previous_close,
            rsi_value=self.rsi.value,
            short_ma=self.short_ma.value,
            previous_short_ma=self._previous_short_ma if self._previous_short_ma is not None else 0.0,
            long_ma=self.long_ma.value,
            previous_long_ma=self._previous_long_ma if self._previous_long_ma is not None else 0.0,
            rsi_overbought=self.config.rsi_overbought,
            show_short_ma=self.config.show_short_ma,
            show_long_ma=self.config.show_long_ma,
        )

    def _update_indicators(self, bar: Bar) -> None:
        """Retain prior bar values before updating all source indicators."""
        close_price = bar.close.as_double()
        if self.short_ma.initialized:
            self._previous_short_ma = self.short_ma.value
        if self.long_ma.initialized:
            self._previous_long_ma = self.long_ma.value
        self._previous_close = self._current_close
        self._current_close = close_price
        self.rsi.update(close_price)
        self.short_ma.update(close_price)
        self.long_ma.update(close_price)

    def _indicators_ready(self) -> bool:
        short_ready = not self.config.show_short_ma or (
            self.short_ma.initialized and self._previous_short_ma is not None
        )
        long_ready = not self.config.show_long_ma or (
            self.long_ma.initialized and self._previous_long_ma is not None
        )
        return self.rsi.initialized and self._previous_close is not None and short_ready and long_ready

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.rsi.reset()
        self.short_ma.reset()
        self.long_ma.reset()
        self._previous_close = None
        self._previous_short_ma = None
        self._previous_long_ma = None
        self._current_close = None
        self._exit_pending = False

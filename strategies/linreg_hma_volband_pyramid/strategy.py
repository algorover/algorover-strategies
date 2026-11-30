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

STRATEGY_SLUG = "linreg-hma-volband-pyramid"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _linear_regression_last(values: list[float]) -> float:
    count = len(values)
    if count < 2:
        raise ValueError("values must contain at least two numbers")
    mean_x = (count - 1) / 2.0
    offset = values[0]
    deviations = [value - offset for value in values]
    mean_deviation = sum(deviations) / count
    covariance = sum(
        (index - mean_x) * (deviation - mean_deviation)
        for index, deviation in enumerate(deviations)
    )
    variance = sum((index - mean_x) ** 2 for index in range(count))
    slope = covariance / variance
    fitted_deviation = mean_deviation + slope * ((count - 1) - mean_x)
    return offset + fitted_deviation


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = max(1, period)
        self._values: deque[float] = deque(maxlen=self.period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denominator = self.period * (self.period + 1) / 2
        self.value = sum(
            item * weight for weight, item in enumerate(self._values, start=1)
        ) / denominator
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _HullMovingAverage3:
    def __init__(self, length: int) -> None:
        period = length // 2
        self._short = _WeightedMovingAverage(max(1, period // 3))
        self._medium = _WeightedMovingAverage(max(1, period // 2))
        self._long = _WeightedMovingAverage(period)
        self._outer = _WeightedMovingAverage(period)

    def update(self, close: float) -> float | None:
        short = self._short.update(close)
        medium = self._medium.update(close)
        long = self._long.update(close)
        if short is None or medium is None or long is None:
            return None
        return self._outer.update(3.0 * short - medium - long)

    def reset(self) -> None:
        self._short.reset()
        self._medium.reset()
        self._long.reset()
        self._outer.reset()


class LinregHmaVolbandPyramidConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    minute_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 250
    slow_ema_length: PositiveInt = 500
    linreg_length: PositiveInt = 25
    hma_length: PositiveInt = 50
    hma_shift: PositiveInt = 1
    trend_filter_enabled: bool = True
    profit_pct: PositiveFloat = 3.0
    loss_pct: PositiveFloat = 10.0
    max_pyramids: PositiveInt = 5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class LinregHmaVolbandPyramid(Strategy):
    """Hourly linreg cross vs 1m HMA with EMA trend filter and long pyramiding.

    FMZ index 3278 (Bitcoin-Quantitative-Band-Trading-Strategy-Based-on-Multiple-Timeframes.md).
    Long when ``crossover(linreg, hma3)`` and fast EMA > slow EMA (filter on). Up to
    five pyramid legs with 3% take-profit and 10% stop measured from entry using
    each bar's close like Pine ``strategy.exit`` tick distances. Daily volume-RSI
    band is plot-only in source and omitted. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` plus native ``1-MINUTE`` HMA feed.

    Every pyramid leg is sized separately through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    per leg, at most ``max_pyramids`` legs; ``order_fraction * max_pyramids`` must fit
    the envelope). A bracket hit, or a net long without a strategy position record,
    cancels open orders and closes the actual position reduce-only, latching until
    flat with nothing pending. After a restart the leg count is rebuilt from the
    open position's entry notional.

    Changelog 2026-09-26: Strategy Refactor V3 per-leg managed sizing, exit latch and
    restart leg/bracket recovery.
    Changelog 2026-08-14: 1m ``hma3`` uses current close with ``[shift]`` lag;
    bracket distances recompute from bar close (not fixed entry pct).
    """

    def __init__(self, config: LinregHmaVolbandPyramidConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        total = float(config.order_fraction) * int(config.max_pyramids)
        if total > float(config.max_total_exposure_fraction) + 1e-12:
            raise ValueError("order_fraction * max_pyramids exceeds exposure envelope")
        if not 0.1 <= config.loss_pct < 100:
            raise ValueError("loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.minute_bar_type = _derive_bar_type(config.instrument_id, config.minute_bar_spec)
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._closes: deque[float] = deque(maxlen=int(config.linreg_length))
        self._hma = _HullMovingAverage3(int(config.hma_length))
        self._hma_history: deque[float] = deque()
        self._hma_signal: float | None = None
        self._prev_linreg: float | None = None
        self._prev_hma_signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._legs = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.minute_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.minute_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.minute_bar_type:
            self._advance_minute(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance_hourly(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.minute_bar_type:
            self._advance_minute(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        exit_now = self._exit_pending
        if is_long and not exit_now:
            if self._entry_price() is None:
                # Net long without a strategy position record: exit rather than hold unprotected.
                exit_now = True
            else:
                if self._legs == 0:
                    self._restore_legs()
                self._refresh_brackets(close=close)
                exit_now = self._bracket_hit(high=high, low=low)

        long_sig = self._advance_hourly(close, trade=True)
        if exit_now:
            self._clear_brackets()
            self._legs = 0
            if self._latch_exit(is_long):
                return
        if self._has_pending() or not long_sig:
            return
        if self._legs >= int(self.config.max_pyramids):
            return
        if self._enter_leg(close):
            self._legs += 1
            self._refresh_brackets(close=close)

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

    def _restore_legs(self) -> None:
        """Rebuild the leg count after a restart from the open position's entry notional."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        pos = positions[0]
        c = self.config
        leg_notional = float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)
        notional = abs(float(pos.quantity)) * float(pos.avg_px_open) * float(self.instrument.multiplier)
        legs = round(notional / leg_notional) if leg_notional > 0.0 else 1
        self._legs = min(int(c.max_pyramids), max(1, legs))

    def _advance_minute(self, close: float) -> None:
        hma_val = self._hma.update(close)
        if hma_val is None:
            return
        self._hma_history.append(float(hma_val))
        shift = int(self.config.hma_shift)
        if len(self._hma_history) > shift:
            self._hma_signal = self._hma_history[-(shift + 1)]

    def _advance_hourly(self, close: float, *, trade: bool) -> bool:
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._closes.append(close)
        long_sig = False
        if (
            trade
            and self._fast_ema.initialized
            and self._slow_ema.initialized
            and len(self._closes) == self._closes.maxlen
            and self._hma_signal is not None
        ):
            linreg = _linear_regression_last(list(self._closes))
            trend_ok = (
                not self.config.trend_filter_enabled
                or float(self._fast_ema.value) > float(self._slow_ema.value)
            )
            if (
                trend_ok
                and self._prev_linreg is not None
                and self._prev_hma_signal is not None
                and self._prev_linreg <= self._prev_hma_signal
                and linreg > self._hma_signal
            ):
                long_sig = True
            self._prev_linreg = linreg
            self._prev_hma_signal = self._hma_signal
        elif len(self._closes) == self._closes.maxlen and self._hma_signal is not None:
            self._prev_linreg = _linear_regression_last(list(self._closes))
            self._prev_hma_signal = self._hma_signal
        return long_sig

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _refresh_brackets(self, *, close: float) -> None:
        entry = self._entry_price()
        if entry is None:
            return
        profit = float(self.config.profit_pct) / 100.0
        loss = float(self.config.loss_pct) / 100.0
        self._take_profit_price = entry + close * profit
        self._stop_price = entry - close * loss

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_leg(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self.unsubscribe_bars(self.minute_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._closes.clear()
        self._hma.reset()
        self._hma_history.clear()
        self._hma_signal = None
        self._prev_linreg = None
        self._prev_hma_signal = None
        self._clear_brackets()
        self._legs = 0
        self._exit_pending = False

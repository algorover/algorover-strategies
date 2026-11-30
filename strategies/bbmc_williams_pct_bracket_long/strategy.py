from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denom = self.period * (self.period + 1) / 2.0
        return sum((index + 1) * item for index, item in enumerate(self._values)) / denom


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(period**0.5))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


class BbmcWilliamsPctBracketLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    baseline_length: PositiveInt = 60
    channel_multiplier: PositiveFloat = 0.2
    williams_length: PositiveInt = 21
    output_ema_length: PositiveInt = 13
    take_profit_pct: PositiveFloat = 0.33
    max_hold_bars: PositiveInt = 90
    warmup_days: PositiveInt = 90


class BbmcWilliamsPctBracketLong(Strategy):
    """MA trendline breakout long with Williams %R filter and percent bracket.

    FMZ index 5658 (震荡突破均线追踪策略MA-Trendline-Breakthrough-Strategy.md).
    Executable Pine: HMA-style BBMC(60) with ATR-range bands; long on
    ``crossover(close, BBMC)`` when scaled Williams output exceeds its EMA(13).
    Take-profit 0.33%; stop at BBMC when close below lower band. Short entries
    are commented out in source — long-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; ``process_orders_on_close`` honored at bar close.

    Review 2026-08-21: refresh stop from current bar before bracket checks so
    Pine ``stop = color.fuchsia ? BBMC : na`` clears when price re-enters band.
    """

    def __init__(self, config: BbmcWilliamsPctBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bbmc = _HmaStream(int(config.baseline_length))
        self._range_ema = ExponentialMovingAverage(int(config.baseline_length))
        self._output_ema = ExponentialMovingAverage(int(config.output_ema_length))
        williams_len = int(config.williams_length)
        self._highs: deque[float] = deque(maxlen=williams_len)
        self._lows: deque[float] = deque(maxlen=williams_len)
        self._prev_close: float | None = None
        self._prev_bbmc: float | None = None
        self._entry_price = 0.0
        self._bars_in_position = 0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id

        state = self._advance(bar, trade=True)
        if state is None:
            return

        is_long = self.portfolio.is_net_long(trade_id)
        if is_long:
            self._bars_in_position += 1
            stop_price = state["stop_price"]
            self._stop_price = float(stop_price) if stop_price is not None else 0.0

        if is_long and self._entry_price > 0.0:
            stop = self._stop_price if self._stop_price > 0.0 else None
            if (
                high >= self._take_profit_price
                or (stop is not None and low <= stop)
                or self._bars_in_position >= int(self.config.max_hold_bars)
            ):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
                return

        if self._has_pending():
            return

        if state["long_entry"] and not is_long:
            self._entry_price = close
            self._bars_in_position = 0
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct) / 100.0)
            self._stop_price = 0.0
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)

        bbmc = self._bbmc.update(close)
        tr = max(high - low, abs(high - close), abs(low - close))
        self._range_ema.update_raw(tr)

        williams_len = int(self.config.williams_length)
        if len(self._highs) < williams_len or bbmc is None or not self._range_ema.initialized:
            self._prev_close = close
            self._prev_bbmc = bbmc
            return None

        upper = max(self._highs)
        lower = min(self._lows)
        width = upper - lower
        output = 100.0 * (close - upper) / width if width > 0.0 else 0.0
        self._output_ema.update_raw(output)
        if not self._output_ema.initialized:
            self._prev_close = close
            self._prev_bbmc = bbmc
            return None

        bbmc_val = float(bbmc)
        rangema = float(self._range_ema.value)
        mult = float(self.config.channel_multiplier)
        upperk = bbmc_val + rangema * mult
        lowerk = bbmc_val - rangema * mult
        color_fuchsia = close < lowerk

        crossed_up = (
            self._prev_close is not None
            and self._prev_bbmc is not None
            and self._prev_close <= self._prev_bbmc
            and close > bbmc_val
        )
        long_entry = crossed_up and output > float(self._output_ema.value)

        stop_price = bbmc_val if color_fuchsia else None
        self._prev_close = close
        self._prev_bbmc = bbmc_val
        if not trade:
            return None

        return {
            "long_entry": long_entry,
            "stop_price": stop_price,
        }

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._bars_in_position = 0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bbmc-williams-pct-bracket-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bbmc-williams-pct-bracket-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._range_ema.reset()
        self._output_ema.reset()
        self._prev_close = None
        self._prev_bbmc = None
        self._clear_brackets()

from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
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


class RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


class RollingStdev:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        mean = sum(self._values) / len(self._values)
        variance = sum((item - mean) ** 2 for item in self._values) / (len(self._values) - 1)
        return math.sqrt(variance)

    def reset(self) -> None:
        self._values.clear()


def crossed_over(prev_left: float, prev_right: float, left: float, right: float) -> bool:
    return prev_left <= prev_right and left > right


class BbVolatilityHybridBreakoutLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    sma_fast: PositiveInt = 10
    sma_slow: PositiveInt = 50
    volume_avg_length: PositiveInt = 20
    volume_mult: PositiveFloat = 1.5
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90


class BbVolatilityHybridBreakoutLong(Strategy):
    """Bollinger breakout plus pattern/volume long with ATR bracket.

    FMZ index 3487 (Hybrid-Trading-Strategy-Based-on-Volatility-Breakout-and-Multiple-
    Technical-Indicators.md). Executable Pine long when ``close > bb_upper`` AND
    (``crossover(close, sma50)`` OR ``crossover(sma10, sma50)``) AND ``volume > 1.5 *
    vol_avg``; close when ``not volatility_breakout and pattern_signal``. Bracket stop
    ``close - 1.5*atr`` / limit ``close + 2*atr`` at entry. VWAP/TWAP are plot-only and
    omitted. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbVolatilityHybridBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb_sma = RollingSma(int(config.bb_length))
        self._bb_stdev = RollingStdev(int(config.bb_length))
        self._sma_fast = RollingSma(int(config.sma_fast))
        self._sma_slow = RollingSma(int(config.sma_slow))
        self._vol_sma = RollingSma(int(config.volume_avg_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_close_sma_slow: tuple[float, float] | None = None
        self._prev_sma_fast_slow: tuple[float, float] | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._entry_atr: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and self._entry_atr is not None and self._stop_price is None:
            average_open_price = self._average_open_price()
            if average_open_price is not None:
                self._stop_price = average_open_price - float(self.config.stop_atr_mult) * self._entry_atr
                self._take_profit_price = average_open_price + float(self.config.take_profit_atr_mult) * self._entry_atr

        if is_long and self._stop_price is not None and low <= self._stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = None
            self._take_profit_price = None
            self._entry_atr = None
            is_long = False
        if is_long and self._take_profit_price is not None and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = None
            self._take_profit_price = None
            self._entry_atr = None
            is_long = False

        if signals["sell"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = None
            self._take_profit_price = None
            self._entry_atr = None
            is_long = False

        if self._has_pending():
            return

        if signals["buy"] and not is_long and signals["atr"] is not None:
            if self._enter(close):
                self._entry_atr = signals["atr"]

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        bb_mid = self._bb_sma.update(close)
        bb_dev = self._bb_stdev.update(close)
        sma_fast = self._sma_fast.update(close)
        sma_slow = self._sma_slow.update(close)
        vol_avg = self._vol_sma.update(volume)
        self._atr.update_raw(high, low, close)

        if (
            bb_mid is None
            or bb_dev is None
            or sma_fast is None
            or sma_slow is None
            or vol_avg is None
            or not self._atr.initialized
        ):
            return None

        bb_upper = bb_mid + float(self.config.bb_mult) * bb_dev
        volatility_breakout = close > bb_upper

        head_shoulders = False
        if self._prev_close_sma_slow is not None:
            head_shoulders = crossed_over(
                self._prev_close_sma_slow[0],
                self._prev_close_sma_slow[1],
                close,
                sma_slow,
            )
        triangle_pattern = False
        if self._prev_sma_fast_slow is not None:
            triangle_pattern = crossed_over(
                self._prev_sma_fast_slow[0],
                self._prev_sma_fast_slow[1],
                sma_fast,
                sma_slow,
            )
        self._prev_close_sma_slow = (close, sma_slow)
        self._prev_sma_fast_slow = (sma_fast, sma_slow)

        pattern_signal = head_shoulders or triangle_pattern
        high_volume = volume > float(self.config.volume_mult) * vol_avg
        buy_signal = volatility_breakout and pattern_signal and high_volume
        sell_signal = not volatility_breakout and pattern_signal

        if not trade:
            return None
        return {
            "buy": buy_signal,
            "sell": sell_signal,
            "atr": float(self._atr.value),
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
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

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-volatility-hybrid-breakout-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-volatility-hybrid-breakout-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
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
        self._bb_sma.reset()
        self._bb_stdev.reset()
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._vol_sma.reset()
        self._atr.reset()
        self._prev_close_sma_slow = None
        self._prev_sma_fast_slow = None
        self._stop_price = None
        self._take_profit_price = None
        self._entry_atr = None

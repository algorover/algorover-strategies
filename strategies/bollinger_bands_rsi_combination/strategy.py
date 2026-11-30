from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveInt
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class SourceBollingerBands:
    """Calculate Pine v4 SMA bands with population standard deviation."""

    def __init__(self, length: int, standard_deviations: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if standard_deviations <= 0.0:
            raise ValueError("standard_deviations must be positive")
        self.length = length
        self.standard_deviations = standard_deviations
        self._values: deque[float] = deque(maxlen=length)
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.upper is not None

    def update(self, value: float) -> None:
        self.previous_upper = self.upper
        self.previous_lower = self.lower
        self._values.append(value)
        if len(self._values) < self.length:
            return
        basis = sum(self._values) / self.length
        deviation = sqrt(sum((item - basis) ** 2 for item in self._values) / self.length)
        offset = self.standard_deviations * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    def reset(self) -> None:
        self._values.clear()
        self.previous_upper = None
        self.previous_lower = None
        self.upper = None
        self.lower = None


def source_signals(
    *,
    previous_close: float,
    close: float,
    previous_lower: float,
    lower: float,
    previous_upper: float,
    upper: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool]:
    """Return the source buy and sell flags as ``(buy_signal, sell_signal)``."""
    buy_signal = previous_close <= previous_lower and close > lower and rsi < rsi_oversold
    sell_signal = previous_close >= previous_upper and close < upper and rsi > rsi_overbought
    return buy_signal, sell_signal


class BollingerBandsRsiCombinationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 440982."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    standard_deviations: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 21
    trade_start_ns: PositiveInt = 1


class BollingerBandsRsiCombinationStrategy(Strategy):
    """Trade close-based Bollinger and RSI reversals on completed daily bars."""

    def __init__(self, config: BollingerBandsRsiCombinationConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = SourceBollingerBands(config.bb_length, config.standard_deviations)
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._bars_in_position = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        previous_close = self._previous_close
        self.bollinger.update(close)
        self.rsi.update_raw(close)
        self._previous_close = close
        if (
            not allow_orders
            or previous_close is None
            or self.bollinger.previous_lower is None
            or self.bollinger.previous_upper is None
            or self.bollinger.lower is None
            or self.bollinger.upper is None
            or not self.rsi.initialized
        ):
            return
        buy_signal, sell_signal = source_signals(
            previous_close=previous_close,
            close=close,
            previous_lower=self.bollinger.previous_lower,
            lower=self.bollinger.lower,
            previous_upper=self.bollinger.previous_upper,
            upper=self.bollinger.upper,
            rsi=self.rsi.value * 100.0,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
        )
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        current_side = self._current_side()
        if current_side:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stop_pct = float(self.config.stop_loss_pct) / 100.0
                stopped = (current_side > 0 and close <= entry * (1.0 - stop_pct)) or (
                    current_side < 0 and close >= entry * (1.0 + stop_pct)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
            if (current_side > 0 and sell_signal) or (current_side < 0 and buy_signal):
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_in_position = 0
            return
        if buy_signal:
            self._submit_market_target(1, close)
        elif sell_signal:
            self._submit_market_target(-1, close)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_target(self, target: PositionSide, close: float) -> None:
        """Open or reverse one source position without same-side pyramiding."""
        current_side = self._current_side()
        if target == current_side:
            return
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=close,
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
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bollinger-bands-rsi-combination",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="bollinger-bands-rsi-combination",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.rsi.reset()
        self._previous_close = None
        self._bars_in_position = 0

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class PineRsi:
    """Calculate Pine RSI with Wilder averages seeded from simple averages."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return

        change = close - self._previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self.period:
                self._average_gain = sum(self._gains) / self.period
                self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period

        if self._average_gain is not None and self._average_loss is not None:
            if self._average_loss == 0.0:
                self.value = 100.0
            elif self._average_gain == 0.0:
                self.value = 0.0
            else:
                ratio = self._average_gain / self._average_loss
                self.value = 100.0 - 100.0 / (1.0 + ratio)
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


class PineCci:
    """Calculate Pine CCI from the source's rolling close-price window."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            return
        average = sum(self._values) / len(self._values)
        mean_deviation = sum(abs(value - average) for value in self._values) / len(
            self._values
        )
        self.value = (
            0.0
            if mean_deviation == 0.0
            else (close - average) / (0.015 * mean_deviation)
        )

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class PineWilliamsR:
    """Calculate Williams percent R from rolling highs, lows, and close."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return
        highest = max(self._highs)
        lowest = min(self._lows)
        price_range = highest - lowest
        self.value = None if price_range == 0.0 else -100.0 * (highest - close) / price_range

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


def entry_signal(
    *,
    rsi: float,
    cci: float,
    williams_r: float,
    rsi_oversold: float,
    rsi_overbought: float,
    cci_oversold: float,
    cci_overbought: float,
    williams_oversold: float,
    williams_overbought: float,
) -> PositionSide:
    """Return 1 for long, -1 for short, or 0 for no strict source signal."""
    if (
        rsi < rsi_oversold
        and cci < cci_oversold
        and williams_r < williams_oversold
    ):
        return 1
    if (
        rsi > rsi_overbought
        and cci > cci_overbought
        and williams_r > williams_overbought
    ):
        return -1
    return 0


def bracket_prices(
    entry_close: float,
    side: PositionSide,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float, float]:
    """Return the source take-profit and stop prices, in that order."""
    if side == 1:
        return (
            entry_close * (1.0 + take_profit_pct / 100.0),
            entry_close * (1.0 - stop_loss_pct / 100.0),
        )
    if side == -1:
        return (
            entry_close * (1.0 - take_profit_pct / 100.0),
            entry_close * (1.0 + stop_loss_pct / 100.0),
        )
    raise ValueError("side must be long or short")


def bracket_touched(
    *,
    side: PositionSide,
    high: float,
    low: float,
    take_profit: float,
    stop_loss: float,
) -> bool:
    """Return whether a completed bar touched either persistent bracket level."""
    if side == 1:
        return high >= take_profit or low <= stop_loss
    if side == -1:
        return low <= take_profit or high >= stop_loss
    return False


STRATEGY_SLUG = "rsi-cci-williams-r-quantitative-trading-strategy"


class RsiCciWilliamsRQuantitativeTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 439835."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    cci_period: PositiveInt = 20
    williams_period: PositiveInt = 14
    rsi_oversold: float = 25.0
    rsi_overbought: float = 75.0
    cci_oversold: float = -130.0
    cci_overbought: float = 130.0
    williams_oversold: float = -85.0
    williams_overbought: float = -15.0
    take_profit_pct: PositiveFloat = 1.2
    stop_loss_pct: PositiveFloat = 0.45
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000091


class RsiCciWilliamsRQuantitativeTradingStrategy(Strategy):
    """Trade the source three-indicator reversal signals with fixed brackets.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source's fixed one-unit quantity maps to
    ``order_fraction``). Entries stay flat-only. A bracket touch cancels open orders and
    closes reduce-only through a persistent latch until the account is actually flat with
    no pending orders. A position without recorded brackets (restart) gets both brackets
    rebuilt from the actual average entry price; a net position without a strategy
    position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exposure snapshot,
    bracket rebuild after restart and exit latch.
    """

    def __init__(self, config: RsiCciWilliamsRQuantitativeTradingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.01 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = PineRsi(config.rsi_period)
        self.cci = PineCci(config.cci_period)
        self.williams_r = PineWilliamsR(config.williams_period)
        self._entry_pending: PositionSide = 0
        self._exit_pending = False
        self._take_profit: float | None = None
        self._stop_loss: float | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.rsi.update(close)
        self.cci.update(close)
        self.williams_r.update(high, low, close)

        current_side = self._current_side()
        pending = self._has_pending() if allow_orders else False
        if current_side != 0:
            self._entry_pending = 0
        elif not pending and (self._entry_pending == 0 or allow_orders):
            # Flat with nothing pending: the exit is complete and no entry is outstanding.
            self._entry_pending = 0
            self._exit_pending = False
            self._take_profit = None
            self._stop_loss = None

        if allow_orders and current_side != 0:
            if not self._exit_pending and (self._take_profit is None or self._stop_loss is None):
                self._rebuild_brackets(current_side)
            if self._exit_pending or bracket_touched(
                side=current_side,
                high=high,
                low=low,
                take_profit=self._take_profit,
                stop_loss=self._stop_loss,
            ):
                self._latch_exit()
                return

        if (
            not allow_orders
            or current_side != 0
            or pending
            or self._entry_pending != 0
            or self._exit_pending
            or not self.rsi.initialized
            or not self.cci.initialized
            or not self.williams_r.initialized
        ):
            return

        assert self.rsi.value is not None
        assert self.cci.value is not None
        assert self.williams_r.value is not None
        side = entry_signal(
            rsi=self.rsi.value,
            cci=self.cci.value,
            williams_r=self.williams_r.value,
            rsi_oversold=self.config.rsi_oversold,
            rsi_overbought=self.config.rsi_overbought,
            cci_oversold=self.config.cci_oversold,
            cci_overbought=self.config.cci_overbought,
            williams_oversold=self.config.williams_oversold,
            williams_overbought=self.config.williams_overbought,
        )
        if side != 0 and self._submit_entry(side, close):
            self._entry_pending = side
            self._take_profit, self._stop_loss = bracket_prices(
                close,
                side,
                self.config.take_profit_pct,
                self.config.stop_loss_pct,
            )

    def _rebuild_brackets(self, side: PositionSide) -> None:
        """Rebuild missing brackets from the actual average entry, or latch an exit."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._take_profit, self._stop_loss = bracket_prices(
            entry, side, self.config.take_profit_pct, self.config.stop_loss_pct,
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until actually flat."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: PositionSide, price: float) -> bool:
        """Submit one managed-size market entry and report whether it was submitted."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.cci.reset()
        self.williams_r.reset()
        self._entry_pending = 0
        self._exit_pending = False
        self._take_profit = None
        self._stop_loss = None

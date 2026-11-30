from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ichimoku-trading-strategy-with-money-management"
LOSS_EXIT_RATIO = 0.93
PROFIT_EXIT_RATIO = 1.30


class _DonchianMidpoint:
    """Maintain the midpoint of the highest high and lowest low."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class _WilderAtr:
    """Match Pine's RMA-based ATR initialization and updates."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._pending: list[float] = []
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        previous_close = self._previous_close
        self._previous_close = close
        true_range = high - low
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        if self.value is None:
            self._pending.append(true_range)
            if len(self._pending) == self._period:
                self.value = sum(self._pending) / self._period
                self._pending.clear()
            return
        self.value = (
            (self._period - 1) * self.value + true_range
        ) / self._period

    def reset(self) -> None:
        self._pending.clear()
        self._previous_close = None
        self.value = None


@dataclass(frozen=True)
class _SignalState:
    enter_long: bool
    exit_bearish: bool


def _evaluate_signals(
    *,
    close: float,
    previous_close: float,
    tenkan: float,
    kijun: float,
    senkou_a: float,
    senkou_b: float,
    cloud_top: float,
    atr: float,
) -> _SignalState:
    """Return the Pine entry and bearish-exit booleans for one closed bar."""

    chikou_bull = close - previous_close > 0.0
    chikou_bear = close - previous_close < 0.0
    enter_long = (
        tenkan >= kijun
        and chikou_bull
        and close > cloud_top
        and senkou_a > senkou_b
        and close > tenkan
        and close - tenkan < 2.0 * atr
        and close - kijun < 3.0 * atr
        and tenkan > cloud_top
        and kijun > cloud_top
    )
    # Preserve Pine operator precedence: the final two clauses are independent OR legs.
    exit_bearish = (
        (tenkan <= kijun and close < cloud_top and chikou_bear)
        or close < kijun
        or close < cloud_top
    )
    return _SignalState(enter_long=enter_long, exit_bearish=exit_bearish)


class IchimokuTradingStrategyWithMoneyManagementConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    span_b_period: PositiveInt = 52
    chikou_offset: PositiveInt = 26
    senkou_offset: PositiveInt = 26
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class IchimokuTradingStrategyWithMoneyManagement(Strategy):
    """Long-only Ichimoku strategy ported from FMZ strategy 435158.

    The source uses daily bars, a 25-bar effective Chikou/cloud offset, repeated
    long entries with Pine's default no-pyramiding behavior, a bearish close,
    a conditional 30 percent profit close, and a 7 percent loss close.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed ``trade_size`` of 1 unit is mapped to
    ``order_fraction``). The 7 percent loss and 30 percent profit references use the
    actual average entry price of the cache position, so they are rebuilt after a restart;
    a net position without a long strategy position record is closed. Every close is
    reduce-only and latches (cancel open orders, keep closing) until actually flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open exit
    reference, exit latch.
    """

    def __init__(
        self,
        config: IchimokuTradingStrategyWithMoneyManagementConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _DonchianMidpoint(int(config.tenkan_period))
        self._kijun = _DonchianMidpoint(int(config.kijun_period))
        self._span_b = _DonchianMidpoint(int(config.span_b_period))
        self._atr = _WilderAtr(14)
        self._closes: deque[float] = deque(maxlen=int(config.chikou_offset))
        self._span_a_history: deque[float] = deque(maxlen=int(config.senkou_offset))
        self._span_b_history: deque[float] = deque(maxlen=int(config.senkou_offset))
        self._exit_pending = False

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
        state = self._advance(bar)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        entry = self._entry_reference() if in_position else None
        if in_position and (not is_long or entry is None):
            # Long-only strategy: a short or a net position without a strategy long record
            # is closed rather than held unprotected.
            self._latch_exit(True)
            return
        if is_long and entry is not None and close < LOSS_EXIT_RATIO * entry:
            if not self._has_pending():
                self._latch_exit(True)
            return
        if state is None or self._has_pending():
            return

        if state.enter_long and not is_long:
            self._enter_long(close)
            return
        if not is_long:
            return

        profit_exit = (
            entry is not None
            and close > PROFIT_EXIT_RATIO * entry
            and self._kijun.value is not None
            and close < self._kijun.value
        )
        if state.exit_bearish or profit_exit:
            self._latch_exit(True)

    def _entry_reference(self) -> float | None:
        """Actual average entry of the strategy long position (also valid after restart)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _advance(self, bar: Bar) -> _SignalState | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._span_b.update(high, low)
        self._atr.update(high, low, close)
        self._closes.append(close)

        if (
            self._tenkan.value is None
            or self._kijun.value is None
            or self._span_b.value is None
            or self._atr.value is None
        ):
            return None
        senkou_a = (self._tenkan.value + self._kijun.value) / 2.0
        senkou_b = self._span_b.value
        self._span_a_history.append(senkou_a)
        self._span_b_history.append(senkou_b)
        if (
            len(self._closes) < self._closes.maxlen
            or len(self._span_a_history) < self._span_a_history.maxlen
        ):
            return None

        previous_close = self._closes[0]
        cloud_top = max(self._span_a_history[0], self._span_b_history[0])
        return _evaluate_signals(
            close=close,
            previous_close=previous_close,
            tenkan=self._tenkan.value,
            kijun=self._kijun.value,
            senkou_a=senkou_a,
            senkou_b=senkou_b,
            cloud_top=cloud_top,
            atr=self._atr.value,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self._tenkan.reset()
        self._kijun.reset()
        self._span_b.reset()
        self._atr.reset()
        self._closes.clear()
        self._span_a_history.clear()
        self._span_b_history.clear()
        self._exit_pending = False

from __future__ import annotations

from datetime import datetime, timezone, timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_dayofweek(dt: datetime) -> int:
    """Map Python weekday to Pine ``dayofweek`` (1=Sunday … 7=Saturday)."""
    return {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 1}[dt.weekday()]


STRATEGY_SLUG = "random-luck-atr-bracket"


class RandomLuckAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    day_of_week: PositiveInt = 1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RandomLuckAtrBracket(Strategy):
    """Weekly random coin-flip entries with symmetric ATR bracket exits.

    FMZ index 3699 (基于随机运气的简单交易策略Simple-Trading-Strategy-Based-on-Random-Luck.md).
    Long when ``result == 1`` and ``dayofweek == day_of_week``; short when ``result == 0``.
    Bracket stop/limit at entry close ± 1×ATR. Pine ``math.random()`` is replaced by a
    deterministic ISO-week hash for reproducible backtests. Pine ``year == year_to_test`` is
    omitted (90-day framework window). Source ``period: 2d`` → ``1-DAY-LAST-EXTERNAL``
    (Binance has no 2d kline).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ``notional_fraction`` balance allocation); one netting position, entries only when
    flat. The entry-time 1xATR stop is the loss exit; every bracket exit latches (cancel
    open orders, keep closing reduce-only until flat with nothing pending). An open
    position without bracket state (for example after a restart, when the entry-time
    ATR is unknown) is closed through the same latch rather than held unprotected.
    """

    def __init__(self, config: RandomLuckAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 1 <= int(config.day_of_week) <= 7:
            raise ValueError("day_of_week must be 1..7 (Pine dayofweek)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(
            int(config.atr_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
            self._atr.handle_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._atr.handle_bar(bar)

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending or (in_position and self._bracket_hit(high, low, is_long=is_long)):
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or not self._atr.initialized or self._has_pending():
            return

        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if _pine_dayofweek(dt) != int(self.config.day_of_week):
            return

        iso_year, iso_week, _ = dt.isocalendar()
        result = (iso_year * 100 + iso_week) % 2
        atr = float(self._atr.value)
        if atr <= 0.0:
            return

        if result == 1:
            if self._enter(OrderSide.BUY, close):
                self._stop_price = close - atr
                self._take_profit_price = close + atr
        elif result == 0:
            if self._enter(OrderSide.SELL, close):
                self._stop_price = close + atr
                self._take_profit_price = close - atr

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Entry-time 1xATR bracket; missing bracket state (e.g. after a restart) exits."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._atr.reset()
        self._stop_price = 0.0
        self._take_profit_price = 0.0

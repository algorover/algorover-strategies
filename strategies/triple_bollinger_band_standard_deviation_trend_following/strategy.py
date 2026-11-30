from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-bollinger-band-standard-deviation-trend-following"


class TripleBollingerBandTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the three-close Bollinger breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class TripleBollingerBandTrendStrategy(Strategy):
    """Trade confirmed Bollinger breakouts with symmetric exit brackets.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    percentage-of-balance ``allocation_pct`` 10 maps to ``leverage x order_fraction``
    0.1). The venue bracket keeps its reduce-only stop at the earliest signal candle
    extreme and one-to-one target. The stop distance comes from the signal candle and
    cannot be rebuilt, so a position found on a completed bar without a working
    reduce-only stop (for example after a restart) is closed through a latch that
    cancels orders and keeps closing reduce-only until flat with nothing pending.
    """

    _CONFIRMATION_BARS = 3

    def __init__(self, config: TripleBollingerBandTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._bars: deque[tuple[float, float, float, float, float]] = deque(
            maxlen=self._CONFIRMATION_BARS,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        # Registered indicators update before historical and live bar callbacks.
        self.register_indicator_for_bars(self.config.bar_type, self.bollinger)
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_ready_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._append_ready_bar(bar)
        in_position = self._current_direction() != 0
        if in_position and not self._exit_pending and not self._has_protective_stop():
            self._exit_pending = True
        if self._exit_pending and self._latch_exit(in_position):
            return
        if len(self._bars) != self._CONFIRMATION_BARS:
            return
        if self._has_pending():
            return
        if self._current_direction() != 0:
            return

        direction = self._signal_direction(tuple(self._bars))
        if direction == 0:
            return

        close = bar.close.as_double()
        stop_price, take_profit_price = self._risk_prices(direction, close, tuple(self._bars))
        self._enter_with_bracket(direction, close, stop_price, take_profit_price)

    def _has_protective_stop(self) -> bool:
        """True while a reduce-only stop order for this strategy is working or in flight."""
        orders = [
            *self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ]
        return any(
            order.order_type == OrderType.STOP_MARKET and order.is_reduce_only for order in orders
        )

    def _append_ready_bar(self, bar: Bar) -> None:
        """Store one close, both bands, low, and high after indicator warm-up."""
        if not self.bollinger.initialized:
            return
        self._bars.append(
            (
                bar.close.as_double(),
                self.bollinger.upper,
                self.bollinger.lower,
                bar.low.as_double(),
                bar.high.as_double(),
            ),
        )

    @staticmethod
    def _signal_direction(bars: tuple[tuple[float, float, float, float, float], ...]) -> int:
        """Return 1 above all upper bands, -1 below all lower bands, or 0."""
        if all(close > upper for close, upper, _lower, _low, _high in bars):
            return 1
        if all(close < lower for close, _upper, lower, _low, _high in bars):
            return -1
        return 0

    @staticmethod
    def _risk_prices(
        direction: int,
        entry_price: float,
        bars: tuple[tuple[float, float, float, float, float], ...],
    ) -> tuple[float, float]:
        """Return the earliest signal bar stop and a one-to-one target."""
        first_bar = bars[0]
        stop_price = first_bar[3] if direction > 0 else first_bar[4]
        target_price = 2.0 * entry_price - stop_price
        return stop_price, target_price

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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

    def _enter_with_bracket(
        self,
        direction: int,
        close: float,
        stop_price: float,
        take_profit_price: float,
    ) -> None:
        """Submit one market entry linked to fixed stop-loss and target orders."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        try:
            stop_trigger = self.instrument.make_price(stop_price)
            take_profit = self.instrument.make_price(take_profit_price)
        except ValueError:
            self.log.warning("Bracket prices are invalid for the instrument")
            return

        # The list contains a market entry and linked protective exit orders.
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            sl_trigger_price=stop_trigger,
            tp_price=take_profit,
            tp_post_only=False,
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._bars.clear()
        self._exit_pending = False

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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


def entry_signal(
    *,
    previous_close: float,
    previous_sma: float,
    close: float,
    sma: float,
    rsi: float,
    rsi_upper: float,
) -> bool:
    """Return the source long signal using strict crossover and RSI rules."""
    crossed_above = previous_close <= previous_sma and close > sma
    return crossed_above and rsi > rsi_upper


def exit_signal(
    *,
    previous_close: float,
    previous_sma: float,
    close: float,
    sma: float,
    rsi: float,
    rsi_lower: float,
) -> bool:
    """Return the source close signal using strict crossunder and RSI rules."""
    crossed_below = previous_close >= previous_sma and close < sma
    return crossed_below and rsi < rsi_lower


class CrossMomentumSmaRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 483674."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 20
    rsi_period: PositiveInt = 8
    rsi_upper: float = 60.0
    rsi_lower: float = 40.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class CrossMomentumSmaRsiStrategy(Strategy):
    """Long-only bar strategy preserving the source SMA-RSI cross system."""

    def __init__(self, config: CrossMomentumSmaRsiConfig) -> None:
        super().__init__(config)
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._closes: deque[float] = deque(maxlen=config.sma_period)
        self._previous_close: float | None = None
        self._previous_sma: float | None = None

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
        previous_sma = self._previous_sma

        self.rsi.update_raw(close)
        self._closes.append(close)
        sma = (
            sum(self._closes) / float(self.config.sma_period)
            if len(self._closes) == self.config.sma_period
            else None
        )

        if allow_orders and self._holding_limit_reached():
            self._previous_close = close
            self._previous_sma = sma
            return

        if (
            allow_orders
            and previous_close is not None
            and previous_sma is not None
            and sma is not None
            and self.rsi.initialized
        ):
            rsi = self.rsi.value * 100.0
            if entry_signal(
                previous_close=previous_close,
                previous_sma=previous_sma,
                close=close,
                sma=sma,
                rsi=rsi,
                rsi_upper=self.config.rsi_upper,
            ):
                self._enter_long(close)
            elif exit_signal(
                previous_close=previous_close,
                previous_sma=previous_sma,
                close=close,
                sma=sma,
                rsi=rsi,
                rsi_lower=self.config.rsi_lower,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._previous_close = close
        self._previous_sma = sma

    def _enter_long(self, price: float) -> None:
        """One managed long target; wait for both open and inflight orders."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return
        if (self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)):
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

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
                strategy_slug="cross-momentum-sma-rsi", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cross-momentum-sma-rsi", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self.rsi.reset()
        self._closes.clear()
        self._previous_close = None
        self._previous_sma = None

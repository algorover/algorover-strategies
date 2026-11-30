from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DakelaxBollingerMeanReversionStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source-compatible daily Bollinger strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.084
    max_hold_bars: PositiveInt = 30
    length: PositiveInt = 20
    upper_multiplier: PositiveFloat = 1.5
    lower_multiplier: PositiveFloat = 2.2
    warmup_days: PositiveInt = 30


class DakelaxBollingerMeanReversionStrategy(Strategy):
    """Add to a long below the lower band and flatten above the upper band."""

    def __init__(self, config: DakelaxBollingerMeanReversionStrategyConfig) -> None:
        super().__init__(config)
        self._held_bars = 0
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        # A unit multiplier exposes one standard deviation around the moving average.
        self.bollinger = BollingerBands(config.length, 1.0)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        # Registered indicators are updated before historical and live bar callbacks.
        self.register_indicator_for_bars(self.config.bar_type, self.bollinger)
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if self._holding_limit_reached():
            return
        if not self.bollinger.initialized:
            return

        upper, lower = self._asymmetric_bands(
            middle=self.bollinger.middle,
            unit_upper=self.bollinger.upper,
            unit_lower=self.bollinger.lower,
            upper_multiplier=self.config.upper_multiplier,
            lower_multiplier=self.config.lower_multiplier,
        )
        close = bar.close.as_double()
        action = self._signal_action(
            close=close,
            upper=upper,
            lower=lower,
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
        )
        if action == 1:
            if (self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                    or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)):
                return
            self._submit_long_order(close)
        elif action == -1:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    @staticmethod
    def _asymmetric_bands(
        *,
        middle: float,
        unit_upper: float,
        unit_lower: float,
        upper_multiplier: float,
        lower_multiplier: float,
    ) -> tuple[float, float]:
        """Return upper and lower bands from the unit standard-deviation bands."""
        upper_deviation = unit_upper - middle
        lower_deviation = middle - unit_lower
        upper = middle + upper_multiplier * upper_deviation
        lower = middle - lower_multiplier * lower_deviation
        return upper, lower

    @staticmethod
    def _signal_action(*, close: float, upper: float, lower: float, is_long: bool) -> int:
        """Return 1 to buy, -1 to flatten, or 0 to leave the position unchanged."""
        if close < lower:
            return 1
        if close > upper and is_long:
            return -1
        return 0

    def _submit_long_order(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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
                strategy_slug="dakelax-xrpusdt-bollinger-mean-reversion", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dakelax-xrpusdt-bollinger-mean-reversion", instrument_id=str(self.config.instrument_id),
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
        self.bollinger.reset()

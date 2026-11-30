from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def source_signals(
    *,
    rsi: float,
    oversold: float,
    overbought: float,
) -> tuple[bool, bool]:
    """Return the source long and short decisions for one completed bar."""
    return rsi <= oversold, rsi >= overbought


def exit_prices(
    *,
    side: OrderSide,
    reference_close: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return the stop and take-profit prices recalculated by the source."""
    stop_fraction = stop_loss_pct / 100.0
    target_fraction = take_profit_pct / 100.0
    if side == OrderSide.BUY:
        return (
            reference_close * (1.0 - stop_fraction),
            reference_close * (1.0 + target_fraction),
        )
    return (
        reference_close * (1.0 + stop_fraction),
        reference_close * (1.0 - target_fraction),
    )


def exit_was_reached(
    *,
    side: OrderSide,
    high: float,
    low: float,
    stop_price: float,
    take_profit_price: float,
) -> bool:
    """Return whether a previously active source exit traded during a bar."""
    if side == OrderSide.BUY:
        return low <= stop_price or high >= take_profit_price
    return high >= stop_price or low <= take_profit_price


class AdaptiveRsiMomentumStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    stop_loss_pct: float = 0.2
    take_profit_pct: float = 0.6
    warmup_days: PositiveInt = 14


class AdaptiveRsiMomentumStrategy(Strategy):
    """Daily bar implementation of FMZ strategy 483518."""

    def __init__(self, config: AdaptiveRsiMomentumStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.rsi_oversold < config.rsi_overbought <= 100.0:
            raise ValueError("RSI thresholds must be ordered within the range from 0 to 100")
        if config.stop_loss_pct < 0.0 or config.take_profit_pct < 0.0:
            raise ValueError("Exit percentages must not be negative")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.position_quantity = 0.0
        self.active_exit_prices: tuple[float, float] | None = None
        self._pending_order_ids: set = set()
        self._last_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.rsi.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._last_price = close
        prior_exits = self.active_exit_prices
        self.rsi.update_raw(close)
        if not self.rsi.initialized or self._pending_order_ids:
            return

        if prior_exits is not None and self.position_quantity != 0.0:
            side = OrderSide.BUY if self.position_quantity > 0.0 else OrderSide.SELL
            if exit_was_reached(
                side=side,
                high=high,
                low=low,
                stop_price=prior_exits[0],
                take_profit_price=prior_exits[1],
            ):
                self._submit_position_target(0.0, "EXIT")
                return

        current_rsi = self.rsi.value * 100.0
        long_signal, short_signal = source_signals(
            rsi=current_rsi,
            oversold=self.config.rsi_oversold,
            overbought=self.config.rsi_overbought,
        )
        if long_signal:
            exits = exit_prices(
                side=OrderSide.BUY,
                reference_close=close,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
            )
            self._submit_position_target(1.0, "LONG", exits)
        elif short_signal:
            exits = exit_prices(
                side=OrderSide.SELL,
                reference_close=close,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
            )
            self._submit_position_target(-1.0, "SHORT", exits)
        elif self.position_quantity > 0.0:
            self.active_exit_prices = exit_prices(
                side=OrderSide.BUY,
                reference_close=close,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
            )
        elif self.position_quantity < 0.0:
            self.active_exit_prices = exit_prices(
                side=OrderSide.SELL,
                reference_close=close,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
            )

    def _submit_position_target(
        self,
        target_quantity: float,
        tag: str,
        exits: tuple[float, float] | None = None,
    ) -> None:
        """Submit the market delta needed for an entry, reversal, or exit."""
        assert self.instrument is not None
        if target_quantity != 0.0:
            signed = 1.0 if target_quantity > 0.0 else -1.0
            target_quantity = signed * self._entry_quantity(self._last_price)
        delta = target_quantity - self.position_quantity
        if abs(delta) < 1e-9:
            if target_quantity == 0.0:
                self.position_quantity = 0.0
            if exits is not None:
                self.active_exit_prices = exits
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if delta > 0.0 else OrderSide.SELL,
            quantity=self.instrument.make_qty(abs(delta)),
            tags=[tag],
        )
        self._pending_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _entry_quantity(self, price: float) -> float:
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        decision = capital_fraction_decision(
            initial_capital=float(self.config.initial_capital),
            leverage=float(self.config.leverage),
            order_fraction=float(self.config.order_fraction),
            max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
            max_equivalent_leverage=(float(self.config.max_equivalent_leverage)
                                     if self.config.max_equivalent_leverage is not None else None),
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
            quantity=quantity.as_double(), price=price,
            contract_multiplier=float(self.instrument.multiplier),
            min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
            min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
        )
        emit_order_sizing_approved(
            strategy_slug="adaptive_rsi_momentum", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_gross_exposure": decision.current_gross_exposure,
                     "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity.as_double()

    def on_order_filled(self, event) -> None:
        """Maintain net position state and activate exits after an entry fill."""
        self._pending_order_ids.discard(event.client_order_id)
        fill_quantity = event.last_qty.as_double()
        signed_fill = fill_quantity if event.order_side == OrderSide.BUY else -fill_quantity
        self.position_quantity += signed_fill
        self.active_exit_prices = None

    def on_order_rejected(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.position_quantity = 0.0
        self.active_exit_prices = None
        self._pending_order_ids.clear()
        self._last_price = 0.0

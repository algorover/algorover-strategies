from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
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


class BollingerBreakoutStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the FMZ hourly Bollinger stop-entry strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_enabled: bool = True
    short_enabled: bool = True
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 1


class BollingerBreakoutStopLoss(Strategy):
    """Trade the FMZ Bollinger stop levels using completed hourly bars."""

    def __init__(self, config: BollingerBreakoutStopLossConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._active_upper: float | None = None
        self._active_lower: float | None = None
        self._bars_in_position = 0
        self._pending_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_bands(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        upper = self._active_upper
        lower = self._active_lower
        self._update_bands(bar.close.as_double())
        if upper is None or lower is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        signal = self._bar_stop_signal(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            upper=upper,
            lower=lower,
        )
        current_side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else (
            -1 if self.portfolio.is_net_short(self.config.instrument_id) else 0
        )
        close = bar.close.as_double()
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
                    self._pending_side = None
                    return
        if current_side:
            if signal is not None and ((current_side > 0 and signal == OrderSide.SELL) or
                                       (current_side < 0 and signal == OrderSide.BUY)):
                reverse_enabled = self.config.short_enabled if signal == OrderSide.SELL else self.config.long_enabled
                self._exit_or_reverse(signal, reverse_enabled, close)
            return
        target = self._pending_side or signal
        if target is not None and self._entry_enabled(target, self.config.long_enabled, self.config.short_enabled):
            self._pending_side = None
            self._enter(close, target)
            self._bars_in_position = 0

    def _update_bands(self, close: float) -> None:
        """Update the indicator and retain the stop levels for the next bar."""
        self.bollinger.update_raw(close, close, close)
        if self.bollinger.initialized:
            self._active_upper = self.bollinger.upper
            self._active_lower = self.bollinger.lower

    @staticmethod
    def _bar_stop_signal(
        *,
        open_price: float,
        high: float,
        low: float,
        upper: float,
        lower: float,
    ) -> OrderSide | None:
        """Return the final stop-entry direction reached during one OHLC bar."""
        hits_upper = high >= upper
        hits_lower = low <= lower
        if hits_upper and hits_lower:
            # Match TradingView's inferred OHLC path: the nearer open extreme trades first.
            high_first = abs(open_price - high) < abs(open_price - low)
            return OrderSide.SELL if high_first else OrderSide.BUY
        if hits_upper:
            return OrderSide.BUY
        if hits_lower:
            return OrderSide.SELL
        return None

    @staticmethod
    def _entry_enabled(side: OrderSide, long_enabled: bool, short_enabled: bool) -> bool:
        """Return whether an FMZ entry switch permits the requested side."""
        return (side == OrderSide.BUY and long_enabled) or (
            side == OrderSide.SELL and short_enabled
        )

    def _exit_or_reverse(self, side: OrderSide, reverse_enabled: bool, price: float) -> None:
        """Close safely, deferring any enabled opposite entry until flat."""
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if reverse_enabled:
            self._pending_side = side
        self._bars_in_position = 0

    def _enter(self, price: float, order_side: OrderSide) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Return the equity-sized quantity, or None when sizing is unavailable."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-breakout-stop-loss", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-breakout-stop-loss",
            instrument_id=str(self.config.instrument_id), context={
                "current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._active_upper = None
        self._active_lower = None
        self._bars_in_position = 0
        self._pending_side = None

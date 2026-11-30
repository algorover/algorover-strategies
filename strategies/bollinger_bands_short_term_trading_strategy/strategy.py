from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BollingerBandsShortTermTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    mult: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 1


class BollingerBandsShortTermTradingStrategy(Strategy):
    """Flip direction when the close crosses the corresponding Bollinger band.

    The source enters long when close crosses above the lower band and enters
    short when close crosses below the upper band. An opposite entry reverses
    the existing net position. No independent exit or protective order exists.
    """

    def __init__(self, config: BollingerBandsShortTermTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._bars_in_position = 0
        self._pending_direction = 0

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance(bar.close.as_double())
        if (signal is None and not self._pending_direction) or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        current_side = 1 if is_long else -1 if is_short else 0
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
                    self._pending_direction = 0
                    return
        target = self._pending_direction or signal or 0
        if target == current_side:
            return
        if current_side:
            if target == 0:
                return
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pending_direction = target
            self._bars_in_position = 0
            return
        if target:
            self._pending_direction = 0
            self._enter(OrderSide.BUY if target > 0 else OrderSide.SELL, close)
            self._bars_in_position = 0

    def _advance(self, close: float) -> int | None:
        """Append one close and return 1 for long, -1 for short, or 0 for none."""
        previous = (self._prev_close, self._prev_upper, self._prev_lower)
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None

        _, upper, lower = bands
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        prev_close, prev_upper, prev_lower = previous
        if prev_close is None or prev_upper is None or prev_lower is None:
            return 0
        return self._cross_signal(
            prev_close=prev_close,
            prev_upper=prev_upper,
            prev_lower=prev_lower,
            close=close,
            upper=upper,
            lower=lower,
        )

    @staticmethod
    def _cross_signal(
        *,
        prev_close: float,
        prev_upper: float,
        prev_lower: float,
        close: float,
        upper: float,
        lower: float,
    ) -> int:
        # The source submits the short entry after the long entry, so short wins
        # in the degenerate case where both crossover conditions are true.
        if prev_close >= prev_upper and close < upper:
            return -1
        if prev_close <= prev_lower and close > lower:
            return 1
        return 0

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.length)
        if len(self._closes) < length:
            return None
        basis = sum(self._closes) / length
        variance = sum((value - basis) ** 2 for value in self._closes) / length
        deviation = float(self.config.mult) * sqrt(variance)
        return basis, basis + deviation, basis - deviation

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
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
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-short-term-trading-strategy",
                error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-bands-short-term-trading-strategy",
            instrument_id=str(self.config.instrument_id), context={
                "current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._bars_in_position = 0
        self._pending_direction = 0

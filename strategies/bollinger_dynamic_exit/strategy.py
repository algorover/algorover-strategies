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


class BollingerDynamicExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 10
    bb_multiplier: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 0.01
    max_total_exposure_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 21


class BollingerDynamicExit(Strategy):
    """Trade Bollinger crossovers and exit when the opposite band is touched.

    The strategy preserves FMZ 483048 signal direction: a close crossing above
    the lower band enters long, while a close crossing below the upper band
    enters short. Longs exit when the high reaches the upper band, and shorts
    exit when the low reaches the lower band.
    """

    def __init__(self, config: BollingerDynamicExitConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._previous_close: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._bars_in_position = 0
        self._pending_direction = 0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if self._has_pending():
            return
        long_entry, short_entry, long_exit, short_exit = signals or (False, False, False, False)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        current_side = 1 if is_long else -1 if is_short else 0
        close = bar.close.as_double()
        if current_side:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stop_pct = float(self.config.stop_loss_pct) / 100.0
                stopped = (current_side > 0 and close <= entry * (1.0 - stop_pct)) or (
                    current_side < 0 and close >= entry * (1.0 + stop_pct)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(instrument_id)
                    self.close_all_positions(instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    self._pending_direction = 0
                    return

        if is_long:
            if short_entry:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._pending_direction = -1
                self._bars_in_position = 0
            elif long_exit:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._bars_in_position = 0
        elif is_short:
            if long_entry:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._pending_direction = 1
                self._bars_in_position = 0
            elif short_exit:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._bars_in_position = 0
        else:
            target = self._pending_direction or (1 if long_entry else -1 if short_entry else 0)
            if target:
                self._pending_direction = 0
                self._enter(OrderSide.BUY if target > 0 else OrderSide.SELL, close)
                self._bars_in_position = 0

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        if len(self._closes) < int(self.config.bb_length):
            return None

        basis, upper, lower = self._bands(tuple(self._closes))
        del basis
        previous_close = self._previous_close
        previous_lower = self._previous_lower
        previous_upper = self._previous_upper
        self._previous_close = close
        self._previous_lower = lower
        self._previous_upper = upper

        if not trade or previous_close is None or previous_lower is None or previous_upper is None:
            return None

        long_entry = previous_close <= previous_lower and close > lower
        short_entry = previous_close >= previous_upper and close < upper
        long_exit = bar.high.as_double() >= upper
        short_exit = bar.low.as_double() <= lower
        return long_entry, short_entry, long_exit, short_exit

    def _bands(self, closes: tuple[float, ...]) -> tuple[float, float, float]:
        length = len(closes)
        basis = sum(closes) / length
        deviation = sqrt(sum((value - basis) ** 2 for value in closes) / length)
        width = float(self.config.bb_multiplier) * deviation
        return basis, basis + width, basis - width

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
        if quantity is None:
            return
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
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-dynamic-exit", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-dynamic-exit",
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
        self._previous_close = None
        self._previous_lower = None
        self._previous_upper = None
        self._bars_in_position = 0
        self._pending_direction = 0

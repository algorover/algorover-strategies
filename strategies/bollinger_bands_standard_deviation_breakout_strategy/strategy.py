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


class BollingerBandsStandardDeviationBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Bollinger Bands breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 2


class BollingerBandsStandardDeviationBreakoutStrategy(Strategy):
    """Trade one-standard-deviation breakouts and exit at the middle band.

    The FMZ multiplier controls a second pair of display-only bands. Entry
    signals always use one standard deviation, so the configured multiplier
    is retained for source compatibility but does not alter order signals.
    """

    def __init__(self, config: BollingerBandsStandardDeviationBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, 1.0)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_middle: float | None = None
        self._previous_lower: float | None = None
        self._bars_in_position = 0
        self._pending_direction = 0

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        if not self.bollinger.initialized:
            return

        upper = self.bollinger.upper
        middle = self.bollinger.middle
        lower = self.bollinger.lower
        signals = self._crossing_signals(
            self._previous_close,
            self._previous_upper,
            self._previous_middle,
            self._previous_lower,
            close,
            upper,
            middle,
            lower,
        )
        self._store_previous(close, upper, middle, lower)

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        long_entry, short_entry, long_exit, short_exit = signals
        current_side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else (
            -1 if self.portfolio.is_net_short(self.config.instrument_id) else 0
        )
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
        target = self._pending_direction or (1 if long_entry else -1 if short_entry else 0)
        if target == current_side:
            return
        if not target and current_side > 0 and long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars_in_position = 0
            return
        if not target and current_side < 0 and short_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars_in_position = 0
            return
        if target == 0:
            return
        if current_side:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pending_direction = target
            self._bars_in_position = 0
            return
        if self._pending_direction:
            target = self._pending_direction
            self._pending_direction = 0
        self._enter_or_reverse(OrderSide.BUY if target > 0 else OrderSide.SELL, close)

    def _update_state(self, bar: Bar) -> None:
        """Warm the indicator and crossing state without emitting orders."""

        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        if self.bollinger.initialized:
            self._store_previous(
                close,
                self.bollinger.upper,
                self.bollinger.middle,
                self.bollinger.lower,
            )

    def _store_previous(self, close: float, upper: float, middle: float, lower: float) -> None:
        self._previous_close = close
        self._previous_upper = upper
        self._previous_middle = middle
        self._previous_lower = lower

    @staticmethod
    def _crossing_signals(
        previous_close: float | None,
        previous_upper: float | None,
        previous_middle: float | None,
        previous_lower: float | None,
        close: float,
        upper: float,
        middle: float,
        lower: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Return entry and exit crossings as a four-boolean tuple."""

        if (
            previous_close is None
            or previous_upper is None
            or previous_middle is None
            or previous_lower is None
        ):
            return False, False, False, False
        long_entry = previous_close <= previous_upper and close > upper
        short_entry = previous_close >= previous_lower and close < lower
        long_exit = previous_close >= previous_middle and close < middle
        short_exit = previous_close <= previous_middle and close > middle
        return long_entry, short_entry, long_exit, short_exit

    def _enter_or_reverse(self, side: OrderSide, close: float) -> None:
        """Submit a new entry, closing an opposite net position first."""

        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-standard-deviation-breakout-strategy",
                error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-standard-deviation-breakout-strategy",
            instrument_id=str(self.config.instrument_id), context={
                "current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_middle = None
        self._previous_lower = None
        self._bars_in_position = 0
        self._pending_direction = 0

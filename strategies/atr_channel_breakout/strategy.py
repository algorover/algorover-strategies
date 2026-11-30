from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrChannelBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 150
    atr_length: PositiveInt = 30
    upperband_offset: PositiveFloat = 4.0
    lowerband_offset: PositiveFloat = 4.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 4


class AtrChannelBreakoutStrategy(Strategy):
    """Trade close breakouts of an SMA-centered ATR channel in both directions."""

    def __init__(self, config: AtrChannelBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.sma_length < 2 or config.atr_length < 2:
            raise ValueError("Indicator periods must be at least 2")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._previous_sma: float | None = None
        self._previous_upper_band: float | None = None
        self._previous_lower_band: float | None = None
        self._entry_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._advance_indicators(bar)
        if signal is None or self._has_pending_orders():
            return

        instrument_id = self.config.instrument_id
        close = float(signal["close"])
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return

        if is_long:
            if signal["enter_short"]:
                self._reverse_position(OrderSide.SELL, close)
            elif signal["exit_long"]:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._clear_risk_state()
            return

        if is_short:
            if signal["enter_long"]:
                self._reverse_position(OrderSide.BUY, close)
            elif signal["exit_short"]:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._clear_risk_state()
            return

        if signal["enter_long"]:
            self._enter(OrderSide.BUY, close)
        elif signal["enter_short"]:
            self._enter(OrderSide.SELL, close)

    def _advance_indicators(self, bar: Bar) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        self._sma.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)

        if not self._sma.initialized or not self._atr.initialized:
            return None

        sma_value = float(self._sma.value)
        atr_value = float(self._atr.value)
        upper_band = sma_value + float(self.config.upperband_offset) * atr_value
        lower_band = sma_value - float(self.config.lowerband_offset) * atr_value
        signal = self._signals(
            previous_close=self._previous_close,
            previous_sma=self._previous_sma,
            previous_upper_band=self._previous_upper_band,
            previous_lower_band=self._previous_lower_band,
            close=close,
            sma=sma_value,
            upper_band=upper_band,
            lower_band=lower_band,
        )
        self._previous_close = close
        self._previous_sma = sma_value
        self._previous_upper_band = upper_band
        self._previous_lower_band = lower_band
        return {
            **signal,
            "close": close,
            "sma": sma_value,
            "atr": atr_value,
            "upper_band": upper_band,
            "lower_band": lower_band,
        }

    @staticmethod
    def _signals(
        *,
        previous_close: float | None,
        previous_sma: float | None,
        previous_upper_band: float | None,
        previous_lower_band: float | None,
        close: float,
        sma: float,
        upper_band: float,
        lower_band: float,
    ) -> dict[str, bool]:
        """Return Pine-compatible crossover signals against current and prior bands."""
        return {
            "enter_long": AtrChannelBreakoutStrategy._crossed_above(
                previous_close,
                previous_upper_band,
                close,
                upper_band,
            ),
            "exit_long": AtrChannelBreakoutStrategy._crossed_below(
                previous_close,
                previous_sma,
                close,
                sma,
            ),
            "enter_short": AtrChannelBreakoutStrategy._crossed_below(
                previous_close,
                previous_lower_band,
                close,
                lower_band,
            ),
            "exit_short": AtrChannelBreakoutStrategy._crossed_above(
                previous_close,
                previous_sma,
                close,
                sma,
            ),
        }

    @staticmethod
    def _crossed_above(
        previous_value: float | None,
        previous_level: float | None,
        value: float,
        level: float,
    ) -> bool:
        return (
            previous_value is not None
            and previous_level is not None
            and previous_value <= previous_level
            and value > level
        )

    @staticmethod
    def _crossed_below(
        previous_value: float | None,
        previous_level: float | None,
        value: float,
        level: float,
    ) -> bool:
        return (
            previous_value is not None
            and previous_level is not None
            and previous_value >= previous_level
            and value < level
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reverse_position(self, order_side: OrderSide, price: float) -> None:
        # Pine strategy.entry reverses an opposing position before opening the new side.
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        self._enter(order_side, price)

    def _enter(self, order_side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )
        self._mark_entry(price)

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short) or self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        stop_hit = (
            close <= self._entry_price * (1.0 - stop_ratio)
            if is_long
            else close >= self._entry_price * (1.0 + stop_ratio)
        )
        if not stop_hit:
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

    def _quantity(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-channel-breakout", error=exc, instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-channel-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._atr.reset()
        self._previous_close = None
        self._previous_sma = None
        self._previous_upper_band = None
        self._previous_lower_band = None
        self._clear_risk_state()

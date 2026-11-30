from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BidirectionalMacdMomentumEmaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    take_profit_ratio: PositiveFloat = 2.0
    stop_loss_ratio: PositiveFloat = 1.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    operation_type: str = "Long & Short"
    max_total_exposure_fraction: PositiveFloat = 0.10
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class BidirectionalMacdMomentumEmaTrend(Strategy):
    """Trade MACD zero-side crossovers confirmed by a long-term EMA.

    The source strategy enters at market and attaches fixed stop-loss and
    take-profit orders calculated from the signal bar close. Its default
    position size is ten percent of current account equity.
    """

    _OPERATION_TYPES = {"Long", "Short", "Long & Short"}

    def __init__(self, config: BidirectionalMacdMomentumEmaTrendConfig) -> None:
        super().__init__(config)
        if config.operation_type not in self._OPERATION_TYPES:
            raise ValueError("operation_type must be Long, Short, or Long & Short")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trend_ema = ExponentialMovingAverage(int(config.ema_length))
        self._fast_ema = ExponentialMovingAverage(int(config.macd_fast))
        self._slow_ema = ExponentialMovingAverage(int(config.macd_slow))
        self._signal_ema = ExponentialMovingAverage(int(config.macd_signal))
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._pending_reversal: OrderSide | None = None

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
        signal = self._advance(bar, trade=True)
        if self._has_inflight_orders():
            return

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        close = bar.close.as_double()

        if self._pending_reversal is not None:
            if self.portfolio.is_flat(instrument_id):
                side = self._pending_reversal
                self._pending_reversal = None
                self._enter_bracket(side, close)
            return

        if signal is None:
            return

        if signal == "long" and not is_long:
            if is_short:
                self.cancel_all_orders(instrument_id)
                self._pending_reversal = OrderSide.BUY
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            self._enter_bracket(OrderSide.BUY, close)
        elif signal == "short" and not is_short:
            if is_long:
                self.cancel_all_orders(instrument_id)
                self._pending_reversal = OrderSide.SELL
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            self._enter_bracket(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        close = bar.close.as_double()
        self._trend_ema.update_raw(close)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None

        macd = float(self._fast_ema.value) - float(self._slow_ema.value)
        self._signal_ema.update_raw(macd)
        if not self._signal_ema.initialized or not self._trend_ema.initialized:
            return None

        signal_line = float(self._signal_ema.value)
        result = self._evaluate_signal(
            close=close,
            trend_ema=float(self._trend_ema.value),
            macd=macd,
            signal=signal_line,
            previous_macd=self._previous_macd,
            previous_signal=self._previous_signal,
            operation_type=self.config.operation_type,
        )
        self._previous_macd = macd
        self._previous_signal = signal_line
        return result if trade else None

    @staticmethod
    def _evaluate_signal(
        *,
        close: float,
        trend_ema: float,
        macd: float,
        signal: float,
        previous_macd: float | None,
        previous_signal: float | None,
        operation_type: str,
    ) -> str | None:
        """Return ``long``, ``short``, or ``None`` for one closed bar."""
        if previous_macd is None or previous_signal is None:
            return None
        crossed_above = macd > signal and previous_macd <= previous_signal
        crossed_below = macd < signal and previous_macd >= previous_signal
        allow_long = operation_type in {"Long", "Long & Short"}
        allow_short = operation_type in {"Short", "Long & Short"}
        if allow_long and close > trend_ema and crossed_above and macd < 0.0:
            return "long"
        if allow_short and close < trend_ema and crossed_below and macd > 0.0:
            return "short"
        return None

    def _has_inflight_orders(self) -> bool:
        # Open bracket children protect a position and must not suppress reversals.
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_bracket(self, side: OrderSide, close: float) -> None:
        quantity = self._quantity(close)
        if quantity is None or self.instrument is None:
            return
        stop_price, profit_price = self._bracket_prices(
            side=side,
            close=close,
            stop_loss_ratio=self.config.stop_loss_ratio,
            take_profit_ratio=self.config.take_profit_ratio,
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=self.instrument.make_price(stop_price),
            tp_price=self.instrument.make_price(profit_price),
            tp_post_only=False,
        )

    @staticmethod
    def _bracket_prices(
        *,
        side: OrderSide,
        close: float,
        stop_loss_ratio: float,
        take_profit_ratio: float,
    ) -> tuple[float, float]:
        """Return the stop and take-profit prices based on the signal close."""
        if side == OrderSide.BUY:
            return (
                close * (1.0 - stop_loss_ratio / 100.0),
                close * (1.0 + take_profit_ratio / 100.0),
            )
        return (
            close * (1.0 + stop_loss_ratio / 100.0),
            close * (1.0 - take_profit_ratio / 100.0),
        )

    def _quantity(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bidirectional-macd-momentum-ema-trend",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bidirectional-macd-momentum-ema-trend",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self._pending_reversal = None

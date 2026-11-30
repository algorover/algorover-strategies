from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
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


class BbBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ Bollinger Bands breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: PositiveFloat = 1.0
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    offset: int = 0
    warmup_days: PositiveInt = 30


class BbBreakoutStrategy(Strategy):
    """Trade close-price crossovers of the current Bollinger Bands.

    The source offset only shifts plots and therefore does not alter trading
    signals. A reversal closes the current position and submits the opposite
    managed-sizing entry on the same signal bar, matching Pine strategy entry
    reversal behavior in a netting account. The previous one-contract budget is
    mapped to ``order_fraction=1.0`` of sizing capital.
    """

    def __init__(self, config: BbBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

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
        lower = self.bollinger.lower
        long_signal, short_signal = self._breakout_signals(
            self._previous_close,
            self._previous_upper,
            self._previous_lower,
            close,
            upper,
            lower,
        )
        self._store_previous(close, upper, lower)

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if long_signal:
            if self.portfolio.is_net_long(self.config.instrument_id):
                return
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal:
            if self.portfolio.is_net_short(self.config.instrument_id):
                return
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _update_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        if self.bollinger.initialized:
            self._store_previous(close, self.bollinger.upper, self.bollinger.lower)

    def _store_previous(self, close: float, upper: float, lower: float) -> None:
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower

    @staticmethod
    def _breakout_signals(
        previous_close: float | None,
        previous_upper: float | None,
        previous_lower: float | None,
        close: float,
        upper: float,
        lower: float,
    ) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for Pine-style crossings."""

        if previous_close is None or previous_upper is None or previous_lower is None:
            return False, False
        long_signal = previous_close <= previous_upper and close > upper
        short_signal = previous_close >= previous_lower and close < lower
        return long_signal, short_signal

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-breakout-strategy', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-breakout-strategy', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None

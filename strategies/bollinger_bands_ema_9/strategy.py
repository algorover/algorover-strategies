from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.indicators import ExponentialMovingAverage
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


class BollingerBandsEma9Config(ManagedStrategyConfig, frozen=True):
    """Configuration for the daily long-only Bollinger and EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_period: PositiveInt = 20
    bollinger_k: PositiveFloat = 2.0
    ema_period: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 30


class BollingerBandsEma9(Strategy):
    """Enter long below the lower band and exit at the EMA.

    The entry comparison intentionally combines the previous close with the
    current lower band. This preserves PineScript's ``close[1] < lower``
    expression instead of comparing both values on the previous bar.
    """

    def __init__(self, config: BollingerBandsEma9Config) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bollinger_period, config.bollinger_k)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.previous_close: float | None = None
        self._bars_in_position = 0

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        prior_close = self.previous_close
        self._update_indicators(bar)
        if not self._indicators_ready() or prior_close is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                if close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0) or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
            if self._exit_signal(close, self.ema.value):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_in_position = 0
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            return
        if self._entry_signal(prior_close, self.bollinger.lower):
            self._enter_long()

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        self.ema.update_raw(close)
        self.previous_close = close

    def _indicators_ready(self) -> bool:
        return self.bollinger.initialized and self.ema.initialized

    @staticmethod
    def _entry_signal(previous_close: float, current_lower_band: float) -> bool:
        """Return whether the previous close is below the current lower band."""

        return previous_close < current_lower_band

    @staticmethod
    def _exit_signal(close: float, ema: float) -> bool:
        """Return whether a long position should close at the current EMA."""

        return close >= ema

    def _enter_long(self) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(self.previous_close or 0.0)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw:self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-ema-9", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-ema-9", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.ema.reset()
        self.previous_close = None
        self._bars_in_position = 0

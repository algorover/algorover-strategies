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


class AtrBandExitStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    ma_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3


class AtrBandExitStrategy(Strategy):
    """Enter long on a close/SMA crossover and preserve the source ATR exits.

    The source centers each ATR band on the current close and immediately
    compares that same close with the band. With positive ATR and multiplier,
    neither exit predicate can become true. This implementation intentionally
    retains those predicates instead of replacing them with trailing bands.
    """

    def __init__(self, config: AtrBandExitStrategyConfig) -> None:
        super().__init__(config)
        if config.atr_period < 2 or config.ma_period < 2:
            raise ValueError("Indicator periods must be at least 2")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._sma = SimpleMovingAverage(int(config.ma_period))
        self._previous_close: float | None = None
        self._previous_ma: float | None = None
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
        if self.portfolio.is_net_long(instrument_id):
            if self._flatten_if_stop(float(signal["close"])):
                return
            if bool(signal["exit_long"]):
                self.close_all_positions(instrument_id, reduce_only=True)
                self._entry_price = 0.0
            return
        if self.portfolio.is_net_short(instrument_id):
            return
        if bool(signal["enter_long"]):
            self._enter_long(float(signal["close"]))

    def _advance_indicators(self, bar: Bar) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        self._sma.update_raw(close)

        if not self._atr.initialized or not self._sma.initialized:
            return None

        ma_value = float(self._sma.value)
        atr_value = float(self._atr.value)
        enter_long = self._crossed_above(
            self._previous_close,
            self._previous_ma,
            close,
            ma_value,
        )
        exit_long = self._band_exit_signal(
            close,
            atr_value,
            float(self.config.atr_multiplier),
        )
        self._previous_close = close
        self._previous_ma = ma_value
        return {
            "enter_long": enter_long,
            "exit_long": exit_long,
            "close": close,
            "ma": ma_value,
            "atr": atr_value,
        }

    @staticmethod
    def _crossed_above(
        previous_close: float | None,
        previous_ma: float | None,
        close: float,
        ma_value: float,
    ) -> bool:
        return (
            previous_close is not None
            and previous_ma is not None
            and previous_close <= previous_ma
            and close > ma_value
        )

    @staticmethod
    def _band_exit_signal(close: float, atr_value: float, multiplier: float) -> bool:
        upper_band = close + multiplier * atr_value
        lower_band = close - multiplier * atr_value
        return close >= upper_band or close <= lower_band

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _flatten_if_stop(self, close: float) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if close > self._entry_price * (1.0 - stop_ratio):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        return True

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = float(price)

    def _quantity(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-band-exit-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-band-exit-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "leverage": decision.leverage,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._sma.reset()
        self._previous_close = None
        self._previous_ma = None
        self._entry_price = 0.0

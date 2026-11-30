from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal["flat", "long", "short"]


class _RollingSeries:
    """Maintain the source SMA and population-standard-deviation windows."""

    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> None:
        self._values.append(value)

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._values.maxlen

    @property
    def mean(self) -> float:
        return sum(self._values) / len(self._values)

    @property
    def standard_deviation(self) -> float:
        mean = self.mean
        return sqrt(sum((value - mean) ** 2 for value in self._values) / len(self._values))


class _SignalState:
    """Calculate bar-close signals without depending on the trading engine."""

    def __init__(self, config: BollingerBandMomentumBreakoutConfig) -> None:
        self._config = config
        self._band_closes = _RollingSeries(int(config.band_length))
        self._ma9_closes = _RollingSeries(int(config.ma9_length))
        self._ma20_closes = _RollingSeries(int(config.ma20_length))
        self._ma60_closes = _RollingSeries(int(config.ma60_length))
        self._ma120_closes = _RollingSeries(int(config.ma120_length))
        self._volumes = _RollingSeries(int(config.daily_volume_length))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_ma60: float | None = None
        self._previous_ma120: float | None = None

    def update(self, bar: Bar) -> dict[str, float | bool] | None:
        """Return initialized signal values, or None while any used window is cold."""
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        for series in (
            self._band_closes,
            self._ma9_closes,
            self._ma20_closes,
            self._ma60_closes,
            self._ma120_closes,
        ):
            series.update(close)
        self._volumes.update(volume)
        self._rsi.update_raw(close)

        required = (
            self._band_closes,
            self._ma9_closes,
            self._ma20_closes,
            self._ma60_closes,
            self._ma120_closes,
            self._volumes,
        )
        if not all(series.initialized for series in required) or not self._rsi.initialized:
            return None

        ma60 = self._ma60_closes.mean
        ma120 = self._ma120_closes.mean
        crossed_below = (
            self._previous_ma60 is not None
            and self._previous_ma120 is not None
            and ma60 < ma120
            and self._previous_ma60 >= self._previous_ma120
        )
        self._previous_ma60 = ma60
        self._previous_ma120 = ma120

        basis = self._band_closes.mean
        deviation = self._band_closes.standard_deviation
        upper = basis + float(self._config.band_std_dev) * deviation
        supper = basis + float(self._config.supper_std_dev) * deviation
        upper1 = basis + float(self._config.upper1_std_dev) * deviation
        lower1 = basis - float(self._config.upper1_std_dev) * deviation
        slower = basis - float(self._config.supper_std_dev) * deviation
        high = bar.high.as_double()
        low = bar.low.as_double()
        buying_volume = 0.0 if high == low else volume * (close - low) / (high - low)
        selling_volume = 0.0 if high == low else volume * (high - close) / (high - low)
        average_volume = self._volumes.mean
        rsi = float(self._rsi.value) * 100.0

        return {
            "long_entry": (
                buying_volume > selling_volume
                and buying_volume > average_volume
                and close > upper1
                and close > supper
                and high > upper
                and rsi < 80.0
            ),
            "short_entry": (
                low < self._ma20_closes.mean
                and low < lower1
                and close < slower
                and crossed_below
            ),
            "close": close,
            "high": high,
            "low": low,
            "ma9": self._ma9_closes.mean,
            "ma20": self._ma20_closes.mean,
            "upper": upper,
            "rsi": rsi,
        }


class BollingerBandMomentumBreakoutConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma9_length: PositiveInt = 9
    ma20_length: PositiveInt = 20
    ma60_length: PositiveInt = 60
    ma120_length: PositiveInt = 120
    daily_volume_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    band_length: PositiveInt = 20
    band_std_dev: PositiveFloat = 2.0
    supper_std_dev: PositiveFloat = 1.5
    upper1_std_dev: PositiveFloat = 1.0
    trade_size: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 6


class BollingerBandMomentumBreakout(Strategy):
    """Port FMZ 441054 momentum breakout and asymmetric exit rules.

    Long entries require buying-volume dominance and an upper-band breakout.
    Short entries require a lower-band breakdown when SMA(60) crosses below
    SMA(120). The source uses a fixed default quantity of one and evaluates its
    unusual open-profit exit expression with that quantity.
    """

    def __init__(self, config: BollingerBandMomentumBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(config)
        self._side: PositionSide = "flat"
        self._entry_price = 0.0
        self._bars_in_position = 0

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
            self._signals.update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        values = self._signals.update(bar)
        if values is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._side = "flat"
            self._entry_price = 0.0
            self._bars_in_position = 0

        if is_long or is_short:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                close = float(values["close"])
                stopped = (is_long and close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                    is_short and close >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self._close_position()
                    return

        if is_long and self._long_exit(values):
            self._close_position()
            return
        if is_short and self._short_exit(values):
            self._close_position()
            return

        close = float(values["close"])
        if bool(values["long_entry"]):
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._submit_entry(OrderSide.BUY, close, "long")
        elif bool(values["short_entry"]):
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._submit_entry(OrderSide.SELL, close, "short")

    def _long_exit(self, values: dict[str, float | bool]) -> bool:
        close = float(values["close"])
        entry = self._entry_price
        if entry <= 0.0:
            return False
        if entry * 1.02 < close:
            return True
        if float(values["low"]) < float(values["ma9"]) and entry < close:
            return True
        if float(values["ma20"]) > close and entry < close:
            return True
        if float(values["rsi"]) > 80.0 and entry < close:
            return True
        open_profit = (close - entry) * float(self.config.trade_size)
        if open_profit < entry * 0.9 - close:
            return True
        return float(values["high"]) < float(values["upper"]) and entry < close

    def _short_exit(self, values: dict[str, float | bool]) -> bool:
        close = float(values["close"])
        entry = self._entry_price
        return entry > 0.0 and (close < entry * 0.98 or float(values["rsi"]) < 20.0)

    def _submit_entry(self, side: OrderSide, close: float, position_side: PositionSide) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(close)
        if quantity is None:
            return
        self._entry_price = close
        self._side = position_side
        self._bars_in_position = 0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
            emit_order_sizing_rejection(strategy_slug="bollinger-band-momentum-breakout", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-band-momentum-breakout", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._side = "flat"
        self._entry_price = 0.0
        self._bars_in_position = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = _SignalState(self.config)
        self._side = "flat"
        self._entry_price = 0.0

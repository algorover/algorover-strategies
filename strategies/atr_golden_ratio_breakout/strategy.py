from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums


def channel_cross_signals(
    *,
    close: float,
    previous_close: float | None,
    upper_level: float,
    previous_upper_level: float | None,
    lower_level: float,
    previous_lower_level: float | None,
) -> tuple[bool, bool]:
    """Return the source long-entry and long-exit crossunder signals."""
    if (
        previous_close is None
        or previous_upper_level is None
        or previous_lower_level is None
    ):
        return False, False
    enter_long = previous_close >= previous_lower_level and close < lower_level
    exit_long = previous_upper_level >= previous_close and upper_level < close
    return enter_long, exit_long


class AtrGoldenRatioBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the long-only ATR channel strategy from FMZ 442844."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 52
    upper_multiplier: PositiveFloat = 1.618
    lower_multiplier: PositiveFloat = 2.618
    warmup_days: PositiveInt = 4


class AtrGoldenRatioBreakout(Strategy):
    """Enter below the lower EMA-ATR band and exit above the upper band."""

    def __init__(self, config: AtrGoldenRatioBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.length)
        self._ema: float | None = None
        self._ema_seed: list[float] = []
        self._previous_close: float | None = None
        self._previous_upper_level: float | None = None
        self._previous_lower_level: float | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        enter_long, exit_long = self._update_signal(bar)
        has_position = bool(
            self.cache.positions_open(instrument_id=self.config.instrument_id)
        )
        if has_position:
            if exit_long:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if enter_long and not self._has_pending_orders():
            self._enter_long()

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Update the source indicators and return ``(enter_long, exit_long)``."""
        close = bar.close.as_double()
        self.atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._update_ema(close)
        if not self.atr.initialized or self._ema is None:
            return False, False

        upper_level = self._ema + self.atr.value * float(self.config.upper_multiplier)
        lower_level = self._ema - self.atr.value * float(self.config.lower_multiplier)
        signals = channel_cross_signals(
            close=close,
            previous_close=self._previous_close,
            upper_level=upper_level,
            previous_upper_level=self._previous_upper_level,
            lower_level=lower_level,
            previous_lower_level=self._previous_lower_level,
        )
        self._previous_close = close
        self._previous_upper_level = upper_level
        self._previous_lower_level = lower_level
        return signals

    def _update_ema(self, close: float) -> None:
        """Update an EMA seeded by the first full-length simple average."""
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == int(self.config.length):
                self._ema = sum(self._ema_seed) / len(self._ema_seed)
            return
        alpha = 2.0 / (int(self.config.length) + 1.0)
        self._ema = alpha * close + (1.0 - alpha) * self._ema

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an active entry order."""
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        """Submit the source strategy's only position-opening order."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price=self._previous_close or 1.0)
            d = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=self._previous_close or 1.0, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=self.config.max_equivalent_leverage)
            quantity = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda q: self.instrument.make_qty(q, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=self._previous_close or 1.0, contract_multiplier=float(self.instrument.multiplier))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

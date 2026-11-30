from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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


class BollingerAwesomeAlertR1StrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the inputs of FMZ strategy 365419."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_use_ema: bool = False
    bb_filter: bool = False
    sqz_filter: bool = False
    bb_length: PositiveInt = 20
    bb_source: str = "close"
    bb_mult: PositiveFloat = 2.0
    fast_ma_len: PositiveInt = 3
    awesome_slow: PositiveInt = 34
    awesome_fast: PositiveInt = 5
    sqz_length: PositiveInt = 100
    sqz_threshold: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 6


@dataclass(frozen=True)
class _Signal:
    """Return structure for one completed bar's entry evaluation."""

    long: bool
    short: bool


class _PineEma:
    """Calculate an EMA with Pine v4's SMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self.seed.append(sample)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
            return self.value

        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * sample + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class _BollingerAwesomeSignalState:
    """Reproduce the source's Bollinger, EMA, AO, and squeeze signal flow."""

    _SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(
        self,
        *,
        bb_use_ema: bool,
        bb_filter: bool,
        sqz_filter: bool,
        bb_length: int,
        bb_source: str,
        bb_mult: float,
        fast_ma_len: int,
        awesome_slow: int,
        awesome_fast: int,
        sqz_length: int,
        sqz_threshold: float,
    ) -> None:
        if bb_source not in self._SOURCES:
            raise ValueError(f"Unsupported Bollinger source: {bb_source}")
        self.bb_use_ema = bb_use_ema
        self.bb_filter = bb_filter
        self.sqz_filter = sqz_filter
        self.bb_length = bb_length
        self.bb_source = bb_source
        self.bb_mult = bb_mult
        self.awesome_slow = awesome_slow
        self.awesome_fast = awesome_fast
        self.sqz_length = sqz_length
        self.sqz_threshold = sqz_threshold
        self.sources: deque[float] = deque(maxlen=bb_length)
        self.hl2_values: deque[float] = deque(maxlen=awesome_slow)
        self.spreads: deque[float] = deque(maxlen=sqz_length)
        self.bb_ema = _PineEma(bb_length)
        self.fast_ema = _PineEma(fast_ma_len)
        self.previous_basis: float | None = None
        self.previous_fast: float | None = None
        self.previous_ao: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> _Signal:
        """Consume one OHLC bar and return source-compatible long/short flags."""
        source = self._source_value(open_, high, low, close)
        self.sources.append(source)
        self.hl2_values.append((high + low) / 2.0)
        ema_basis = self.bb_ema.update(source)
        fast = self.fast_ema.update(source)

        basis: float | None = None
        upper: float | None = None
        lower: float | None = None
        squeeze: float | None = None
        if len(self.sources) == self.bb_length:
            sma_basis = sum(self.sources) / self.bb_length
            basis = ema_basis if self.bb_use_ema else sma_basis
            assert basis is not None
            variance = sum((value - sma_basis) ** 2 for value in self.sources) / self.bb_length
            deviation = self.bb_mult * sqrt(variance)
            upper = basis + deviation
            lower = basis - deviation
            spread = upper - lower
            self.spreads.append(spread)
            if len(self.spreads) == self.sqz_length:
                average_spread = sum(self.spreads) / self.sqz_length
                squeeze = spread / average_spread * 100.0 if average_spread else 0.0

        ao: float | None = None
        if len(self.hl2_values) >= self.awesome_slow:
            values = list(self.hl2_values)
            fast_sma = sum(values[-self.awesome_fast :]) / self.awesome_fast
            slow_sma = sum(values[-self.awesome_slow :]) / self.awesome_slow
            ao = fast_sma - slow_sma

        long_signal = False
        short_signal = False
        if (
            basis is not None
            and upper is not None
            and lower is not None
            and fast is not None
            and ao is not None
            and self.previous_basis is not None
            and self.previous_fast is not None
        ):
            crossed_up = fast > basis and self.previous_fast <= self.previous_basis
            crossed_down = fast < basis and self.previous_fast >= self.previous_basis
            ao_rising = self.previous_ao is not None and ao > self.previous_ao
            band_long_ok = not self.bb_filter or close < upper
            band_short_ok = not self.bb_filter or close > lower
            squeeze_ok = not self.sqz_filter or (
                squeeze is not None and squeeze > self.sqz_threshold
            )
            long_signal = crossed_up and close > basis and ao_rising and band_long_ok and squeeze_ok
            short_signal = crossed_down and close < basis and not ao_rising and band_short_ok and squeeze_ok

        self.previous_basis = basis
        self.previous_fast = fast
        self.previous_ao = ao
        return _Signal(long=long_signal, short=short_signal)

    def _source_value(self, open_: float, high: float, low: float, close: float) -> float:
        values = {
            "close": close,
            "high": high,
            "low": low,
            "open": open_,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close + close) / 4.0,
            "ohlc4": (open_ + high + low + close) / 4.0,
        }
        return values[self.bb_source]

    def reset(self) -> None:
        self.sources.clear()
        self.hl2_values.clear()
        self.spreads.clear()
        self.bb_ema.reset()
        self.fast_ema.reset()
        self.previous_basis = None
        self.previous_fast = None
        self.previous_ao = None


class BollingerAwesomeAlertR1Strategy(Strategy):
    """Trade Bollinger midline crossovers filtered by Awesome Oscillator direction."""

    def __init__(self, config: BollingerAwesomeAlertR1StrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_state = _BollingerAwesomeSignalState(
            bb_use_ema=config.bb_use_ema,
            bb_filter=config.bb_filter,
            sqz_filter=config.sqz_filter,
            bb_length=config.bb_length,
            bb_source=config.bb_source,
            bb_mult=config.bb_mult,
            fast_ma_len=config.fast_ma_len,
            awesome_slow=config.awesome_slow,
            awesome_fast=config.awesome_fast,
            sqz_length=config.sqz_length,
            sqz_threshold=config.sqz_threshold,
        )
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar)
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                price = bar.close.as_double()
                stopped = (is_long and price <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                    is_short and price >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        else:
            self._bars_in_position = 0
        if not signal.long and not signal.short:
            return

        if signal.long and not self.portfolio.is_net_long(self.config.instrument_id):
            self._reverse_to(OrderSide.BUY, bar.close.as_double())
        elif signal.short and not self.portfolio.is_net_short(self.config.instrument_id):
            self._reverse_to(OrderSide.SELL, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> _Signal:
        return self.signal_state.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Close an opposite net position and enter the source signal direction."""
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._bars_in_position = 0
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-awesome-alert-r1", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-awesome-alert-r1",
            instrument_id=str(self.config.instrument_id), context={"current_equity":equity,
            "current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
            "target_notional":decision.target_notional,"quantity":quantity.as_double(),
            "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._bars_in_position = 0

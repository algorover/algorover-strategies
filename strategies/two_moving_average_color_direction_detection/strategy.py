from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "two-moving-average-color-direction-detection"


def cross_signal(
    previous_first: float,
    current_first: float,
    previous_second: float,
    current_second: float,
) -> str | None:
    """Reproduce both source crossunder branches and preserve their inverted side mapping."""
    if previous_first >= previous_second and current_first < current_second:
        return "LONG"
    if previous_second >= previous_first and current_second < current_first:
        return "SHORT"
    return None


def source_price(bar: Bar, name: str) -> float:
    """Return a common Pine price source and reject unsupported names."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class _MovingAverageVariant:
    """Reproduce the FMZ source's eleven moving-average options with per-bar state."""

    SUPPORTED = {"SMA", "EMA", "WMA", "VWMA", "SMMA", "DEMA", "TEMA", "HullMA", "ZEMA", "TMA", "SSMA"}

    def __init__(self, kind: str, length: int) -> None:
        if kind not in self.SUPPORTED:
            raise ValueError(f"Unsupported moving average type: {kind}")
        self.kind = kind
        self.length = length
        self.values: deque[float] = deque(maxlen=max(length * 3, length + 4))
        self.volumes: deque[float] = deque(maxlen=length)
        self.ema_1: float | None = None
        self.ema_2: float | None = None
        self.ema_3: float | None = None
        self.smma: float | None = None
        self.ssma_1 = 0.0
        self.ssma_2 = 0.0
        self.value = 0.0
        self.initialized = False

    @staticmethod
    def _wma(values: list[float], length: int) -> float:
        window = values[-length:]
        weights = range(1, len(window) + 1)
        return sum(value * weight for value, weight in zip(window, weights, strict=True)) / sum(weights)

    @staticmethod
    def _ema(previous: float | None, value: float, length: int) -> float:
        return value if previous is None else previous + 2.0 / (length + 1.0) * (value - previous)

    def update(self, value: float, volume: float) -> None:
        self.values.append(value)
        self.volumes.append(volume)
        values = list(self.values)
        if self.kind == "SMA":
            self.value = sum(values[-self.length :]) / min(len(values), self.length)
        elif self.kind == "WMA":
            self.value = self._wma(values, min(len(values), self.length))
        elif self.kind == "VWMA":
            prices = values[-self.length :]
            volumes = list(self.volumes)[-len(prices) :]
            denominator = sum(volumes)
            self.value = sum(p * v for p, v in zip(prices, volumes, strict=True)) / denominator if denominator else prices[-1]
        elif self.kind == "SMMA":
            if self.smma is None:
                self.smma = sum(values[-self.length :]) / min(len(values), self.length)
            else:
                self.smma = (self.smma * (self.length - 1) + value) / self.length
            self.value = self.smma
        elif self.kind == "HullMA":
            half = max(1, self.length // 2)
            first = self._wma(values, min(len(values), half))
            second = self._wma(values, min(len(values), self.length))
            synthetic = [2.0 * first - second]
            self.value = self._wma(synthetic, min(len(synthetic), max(1, round(math.sqrt(self.length)))))
        elif self.kind == "SSMA":
            a1 = math.exp(-1.414 * 3.14159 / self.length)
            c2 = 2.0 * a1 * math.cos(1.414 * 3.14159 / self.length)
            c3 = -a1 * a1
            c1 = 1.0 - c2 - c3
            previous_source = values[-2] if len(values) > 1 else 0.0
            current = c1 * (value + previous_source) / 2.0 + c2 * self.ssma_1 + c3 * self.ssma_2
            self.ssma_2, self.ssma_1 = self.ssma_1, current
            self.value = current
        else:
            self.ema_1 = self._ema(self.ema_1, value, self.length)
            self.ema_2 = self._ema(self.ema_2, self.ema_1, self.length)
            self.ema_3 = self._ema(self.ema_3, self.ema_2, self.length)
            if self.kind == "EMA":
                self.value = self.ema_1
            elif self.kind == "DEMA":
                self.value = 2.0 * self.ema_1 - self.ema_2
            elif self.kind == "TEMA":
                self.value = 3.0 * (self.ema_1 - self.ema_2) + self.ema_3
            elif self.kind == "ZEMA":
                self.value = self.ema_1 + (self.ema_1 - self.ema_2)
            else:  # TMA
                first_sma = sum(values[-self.length :]) / min(len(values), self.length)
                self.value = first_sma
        self.initialized = len(self.values) >= self.length

    def reset(self) -> None:
        self.__init__(self.kind, self.length)


class TwoMovingAverageColorDirectionDetectionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 364535 dual-MA cross configuration; reaction only affects source coloring."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    ma_type_1: str = "SMA"
    ma_length_1: PositiveInt = 20
    source_1: str = "close"
    reaction_1: PositiveInt = 3
    ma_type_2: str = "SMA"
    ma_length_2: PositiveInt = 8
    source_2: str = "close"
    reaction_2: PositiveInt = 3
    warmup_days: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0768


class TwoMovingAverageColorDirectionDetection(Strategy):
    """Faithful migration of FMZ 364535's final dual-MA crossunder trading rules."""

    def __init__(self, config: TwoMovingAverageColorDirectionDetectionConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        # Source location only describes bar generation; matching intervals use the supplied bar_type.
        self.signal_bar_type = config.bar_type
        self.first = _MovingAverageVariant(config.ma_type_1, config.ma_length_1)
        self.second = _MovingAverageVariant(config.ma_type_2, config.ma_length_2)
        self.previous_first: float | None = None
        self.previous_second: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._route(bar, self._advance(bar))

    def _advance(self, bar: Bar) -> int:
        signal = self._process_bar(bar, allow_orders=True)
        return 0 if signal is None else (1 if signal == "LONG" else -1)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> str | None:
        self.first.update(source_price(bar, self.config.source_1), bar.volume.as_double())
        self.second.update(source_price(bar, self.config.source_2), bar.volume.as_double())
        if not self.first.initialized or not self.second.initialized:
            return
        signal = None
        if self.previous_first is not None and self.previous_second is not None:
            signal = cross_signal(
                self.previous_first,
                self.first.value,
                self.previous_second,
                self.second.value,
            )
        self.previous_first = self.first.value
        self.previous_second = self.second.value
        return signal if allow_orders else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _route(self, bar: Bar, direction: int) -> None:
        """V3 routing: exit latch, percent stop, then close-first reversals."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit(True)
            return
        if direction == 0 or self._has_pending():
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.first.reset()
        self.second.reset()
        self.previous_first = None
        self.previous_second = None

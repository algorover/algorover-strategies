from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from itertools import pairwise
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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


@dataclass(frozen=True, slots=True)
class PriceBar:
    source_start: int
    source_end: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class Fractal:
    bar_index: int
    kind: Literal["top", "bottom"]
    price: float


@dataclass(frozen=True, slots=True)
class Stroke:
    start: Fractal
    end: Fractal
    direction: Literal[-1, 1]
    high: float
    low: float


@dataclass(frozen=True, slots=True)
class Centre:
    start_stroke: int
    end_stroke: int
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class ChanSignal:
    direction: int
    strength: float
    centre_position: int
    normalized_bars: int
    fractals: int
    strokes: int
    centres: int


def normalize_inclusions(source: list[PriceBar]) -> list[PriceBar]:
    if not source:
        return []
    result = [source[0]]
    direction = 0
    for current in source[1:]:
        previous = result[-1]
        included = (current.high <= previous.high and current.low >= previous.low) or (
            current.high >= previous.high and current.low <= previous.low
        )
        if not included:
            if current.high > previous.high and current.low > previous.low:
                direction = 1
            elif current.high < previous.high and current.low < previous.low:
                direction = -1
            elif current.close != previous.close:
                direction = 1 if current.close > previous.close else -1
            result.append(current)
            continue
        merge_direction = direction
        if merge_direction == 0:
            merge_direction = 1 if current.close >= previous.close else -1
        high = max(previous.high, current.high) if merge_direction > 0 else min(previous.high, current.high)
        low = max(previous.low, current.low) if merge_direction > 0 else min(previous.low, current.low)
        result[-1] = PriceBar(
            source_start=previous.source_start,
            source_end=current.source_end,
            open=previous.open,
            high=high,
            low=low,
            close=current.close,
            volume=previous.volume + current.volume,
        )
    return result


def strict_fractals(bars: list[PriceBar]) -> list[Fractal]:
    result: list[Fractal] = []
    for index in range(1, len(bars) - 1):
        previous, current, following = bars[index - 1 : index + 2]
        top = current.high > previous.high and current.high > following.high and current.low > previous.low and current.low > following.low
        bottom = current.low < previous.low and current.low < following.low and current.high < previous.high and current.high < following.high
        if top:
            result.append(Fractal(index, "top", current.high))
        elif bottom:
            result.append(Fractal(index, "bottom", current.low))
    return result


def confirm_fractals(fractals: list[Fractal], min_separation: int = 4) -> list[Fractal]:
    confirmed: list[Fractal] = []
    for candidate in fractals:
        if not confirmed:
            confirmed.append(candidate)
            continue
        previous = confirmed[-1]
        if candidate.kind == previous.kind:
            more_extreme = candidate.price >= previous.price if candidate.kind == "top" else candidate.price <= previous.price
            if more_extreme:
                confirmed[-1] = candidate
            continue
        if candidate.bar_index - previous.bar_index < min_separation:
            continue
        valid = (previous.kind == "bottom" and candidate.price > previous.price) or (
            previous.kind == "top" and candidate.price < previous.price
        )
        if valid:
            confirmed.append(candidate)
    return confirmed


def build_strokes(fractals: list[Fractal]) -> list[Stroke]:
    return [
        Stroke(start, end, 1 if start.kind == "bottom" else -1, max(start.price, end.price), min(start.price, end.price))
        for start, end in pairwise(fractals)
    ]


def build_centres(strokes: list[Stroke]) -> list[Centre]:
    centres: list[Centre] = []
    for index in range(2, len(strokes)):
        window = strokes[index - 2 : index + 1]
        lower, upper = max(x.low for x in window), min(x.high for x in window)
        if lower >= upper:
            continue
        candidate = Centre(index - 2, index, lower, upper)
        if centres and candidate.start_stroke <= centres[-1].end_stroke:
            overlap_lower, overlap_upper = max(centres[-1].lower, lower), min(centres[-1].upper, upper)
            if overlap_lower < overlap_upper:
                previous = centres[-1]
                centres[-1] = Centre(previous.start_stroke, candidate.end_stroke, overlap_lower, overlap_upper)
                continue
        centres.append(candidate)
    return centres


def analyze_chan(source: list[PriceBar], min_stroke_pct: float) -> ChanSignal:
    normalized = normalize_inclusions(source)
    fractals = confirm_fractals(strict_fractals(normalized))
    strokes = build_strokes(fractals)
    centres = build_centres(strokes)
    direction = strokes[-1].direction if strokes else 0
    strength = 0.0
    if strokes and source:
        strength = (strokes[-1].high - strokes[-1].low) / max(source[-1].close, 1e-12)
    centre_position = 0
    if centres and source:
        centre_position = 1 if source[-1].close > centres[-1].upper else -1 if source[-1].close < centres[-1].lower else 0
    if strength < min_stroke_pct or (direction > 0 and centre_position < 0) or (direction < 0 and centre_position > 0):
        direction = 0
    return ChanSignal(direction, strength, centre_position, len(normalized), len(fractals), len(strokes), len(centres))


class BtcChanSwingQuantelseConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    veto_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    window: PositiveInt = 120
    min_stroke_pct: PositiveFloat = 0.015
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    rsi_period: PositiveInt = 14
    rsi_low: PositiveFloat = 30.0
    rsi_high: PositiveFloat = 70.0
    atr_period: PositiveInt = 14
    max_atr_pct: PositiveFloat = 0.06
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 240


class BtcChanSwingQuantelse(Strategy):
    """QuantElse Chan stroke/centre alpha with MACD-RSI confirmation and ATR veto."""

    def __init__(self, config: BtcChanSwingQuantelseConfig) -> None:
        super().__init__(config)
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.veto_bar_type = BarType.from_str(f"{config.instrument_id}-{config.veto_bar_spec}")
        self._bars: deque[PriceBar] = deque(maxlen=int(config.window))
        self._source_index = 0
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_period))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_period))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._vetoed = True
        self.last_chan = ChanSignal(0, 0.0, 0, 0, 0, 0, 0)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in {self.signal_bar_type, self.veto_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        signal = self._advance(bar, trade=True)
        if bar.bar_type != self.signal_bar_type:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if self._loss_exit_hit(close, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal > 0 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signal < 0 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        if bar.bar_type == self.veto_bar_type:
            close = bar.close.as_double()
            self._atr.handle_bar(bar)
            self._vetoed = not self._atr.initialized or float(self._atr.value) / max(close, 1e-12) >= float(self.config.max_atr_pct)
        if bar.bar_type != self.signal_bar_type:
            return 0
        close = bar.close.as_double()
        self._bars.append(PriceBar(self._source_index, self._source_index, bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), close, bar.volume.as_double()))
        self._source_index += 1
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            self._macd_signal.update_raw(float(self._macd_fast.value) - float(self._macd_slow.value))
        if not trade or len(self._bars) < int(self.config.window) or not self._macd_signal.initialized or not self._rsi.initialized:
            return 0
        self.last_chan = analyze_chan(list(self._bars), float(self.config.min_stroke_pct))
        hist = float(self._macd_fast.value) - float(self._macd_slow.value) - float(self._macd_signal.value)
        rsi = float(self._rsi.value)
        confirmation = 1 if hist > 0.0 and rsi < float(self.config.rsi_high) else -1 if hist < 0.0 and rsi > float(self.config.rsi_low) else 0
        return self.last_chan.direction if self.last_chan.direction == confirmation and not self._vetoed else 0

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _qty(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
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
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-chan-swing-quantelse",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-chan-swing-quantelse",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, price: float, *, is_long: bool, is_short: bool) -> bool:
        entry_price = self._average_entry_price()
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and price <= entry_price * (1.0 - stop_fraction)) or (
            is_short and price >= entry_price * (1.0 + stop_fraction)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in {self.signal_bar_type, self.veto_bar_type}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._bars.clear(); self._source_index = 0
        self._macd_fast.reset(); self._macd_slow.reset(); self._macd_signal.reset(); self._rsi.reset(); self._atr.reset()
        self._vetoed = True
        self.last_chan = ChanSignal(0, 0.0, 0, 0, 0, 0, 0)

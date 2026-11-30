from __future__ import annotations

from collections import deque
from datetime import UTC, date, datetime, timedelta
from math import sqrt
from typing import Protocol

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smooth-ha-candles-mtf-v1"


class SmoothHaCandlesMtfV1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Smooth HA Candles MTF v1 port."""

    instrument_id: InstrumentId
    bar_type: BarType
    higher_timeframe: str = "D"
    ma_type: str = "AVG"
    show_ma: bool = True
    ma_length: PositiveInt = 25
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class _Node(Protocol):
    def update(self, value: float) -> float | None: ...

    def reset(self) -> None: ...


class _Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = max(1, length)
        self.values: deque[float] = deque(maxlen=self.length)
        self.denominator = self.length * (self.length + 1) / 2.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.length:
            return None
        return sum(weight * item for weight, item in enumerate(self.values, start=1)) / self.denominator

    def reset(self) -> None:
        self.values.clear()


class _Dema:
    def __init__(self, length: int) -> None:
        self.first = _Ema(length)
        self.second = _Ema(length)

    def update(self, value: float) -> float:
        first = self.first.update(value)
        second = self.second.update(first)
        return 2.0 * first - second

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()


class _Tema:
    def __init__(self, length: int) -> None:
        self.first = _Ema(length)
        self.second = _Ema(length)
        self.third = _Ema(length)

    def update(self, value: float) -> float:
        first = self.first.update(value)
        second = self.second.update(first)
        third = self.third.update(second)
        return 3.0 * (first - second) + third

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()
        self.third.reset()


class _TripleComposite:
    def __init__(self, first: _Node, second: _Node, third: _Node) -> None:
        self.first = first
        self.second = second
        self.third = third

    def update(self, value: float) -> float | None:
        first = self.first.update(value)
        if first is None:
            return None
        second = self.second.update(first)
        if second is None:
            return None
        third = self.third.update(second)
        if third is None:
            return None
        return 3.0 * (first - second) + third

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()
        self.third.reset()


class _Hma:
    def __init__(self, length: int) -> None:
        self.half = _Wma(max(1, length // 2))
        self.full = _Wma(length)
        self.root = _Wma(max(1, round(sqrt(length))))

    def update(self, value: float) -> float | None:
        half = self.half.update(value)
        full = self.full.update(value)
        if half is None or full is None:
            return None
        return self.root.update(2.0 * half - full)

    def reset(self) -> None:
        self.half.reset()
        self.full.reset()
        self.root.reset()


class _Zlema:
    def __init__(self, length: int) -> None:
        self.lag = max(0, round((length - 1) / 2))
        self.values: deque[float] = deque(maxlen=self.lag + 1)
        self.ema = _Ema(length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) <= self.lag:
            return None
        lagged = self.values[0]
        return self.ema.update(value + (value - lagged))

    def reset(self) -> None:
        self.values.clear()
        self.ema.reset()


class _ZeroLagFrom:
    def __init__(self, length: int, downstream: _Node) -> None:
        self.lag = max(0, round((length - 1) / 2))
        self.values: deque[float] = deque(maxlen=self.lag + 1)
        self.downstream = downstream

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) <= self.lag:
            return None
        lagged = self.values[0]
        return self.downstream.update(value + (value - lagged))

    def reset(self) -> None:
        self.values.clear()
        self.downstream.reset()


class _Llema:
    def __init__(self, length: int) -> None:
        self.values: deque[float] = deque(maxlen=3)
        self.ema = _Ema(length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < 3:
            return None
        oldest, previous, current = self.values
        return self.ema.update(0.25 * current + 0.5 * previous + 0.25 * oldest)

    def reset(self) -> None:
        self.values.clear()
        self.ema.reset()


class _Nma:
    def __init__(self, length: int, second_length: int = 26) -> None:
        ratio = length / second_length
        self.factor = ratio * (length - 1) / (length - ratio)
        self.first = _Ema(length)
        self.second = _Ema(second_length)

    def update(self, value: float) -> float:
        first = self.first.update(value)
        second = self.second.update(first)
        return (1.0 + self.factor) * first - self.factor * second

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()


class _Average:
    def __init__(self, left: _Node, right: _Node) -> None:
        self.left = left
        self.right = right

    def update(self, value: float) -> float | None:
        left = self.left.update(value)
        right = self.right.update(value)
        if left is None or right is None:
            return None
        return (left + right) / 2.0

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()


def _make_ma(ma_type: str, length: int) -> _Node:
    """Return a stateful implementation of one Pine moving-average option."""
    factories = {
        "EMA": lambda: _Ema(length),
        "DEMA": lambda: _Dema(length),
        "TEMA": lambda: _Tema(length),
        "TDEMA": lambda: _TripleComposite(_Dema(length), _Dema(length), _Dema(length)),
        "TTEMA": lambda: _TripleComposite(_Tema(length), _Tema(length), _Tema(length)),
        "THMA": lambda: _TripleComposite(_Hma(length), _Hma(length), _Hma(length)),
        "ZLEMA": lambda: _Zlema(length),
        "ZLDEMA": lambda: _ZeroLagFrom(length, _Dema(length)),
        "ZLTEMA": lambda: _ZeroLagFrom(length, _Tema(length)),
        "DZLEMA": lambda: _DemaFrom(lambda: _Zlema(length)),
        "TZLEMA": lambda: _TemaFrom(lambda: _Zlema(length)),
        "LLEMA": lambda: _Llema(length),
        "NMA": lambda: _Nma(length),
        "AVG": lambda: _Average(
            _TripleComposite(_Tema(length), _Tema(length), _Tema(length)),
            _TripleComposite(_Dema(length), _Dema(length), _Dema(length)),
        ),
    }
    try:
        return factories[ma_type]()
    except KeyError as exc:
        raise ValueError(f"Unsupported ma_type: {ma_type}") from exc


class _DemaFrom:
    def __init__(self, factory) -> None:
        self.first = factory()
        self.second = factory()

    def update(self, value: float) -> float | None:
        first = self.first.update(value)
        if first is None:
            return None
        second = self.second.update(first)
        return None if second is None else 2.0 * first - second

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()


class _TemaFrom:
    def __init__(self, factory) -> None:
        self.first = factory()
        self.second = factory()
        self.third = factory()

    def update(self, value: float) -> float | None:
        first = self.first.update(value)
        if first is None:
            return None
        second = self.second.update(first)
        if second is None:
            return None
        third = self.third.update(second)
        return None if third is None else 3.0 * (first - second) + third

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()
        self.third.reset()


class _DailyHeikinAshiSampler:
    """Aggregate source bars and return the previous completed daily HA candle."""

    def __init__(self) -> None:
        self.day: date | None = None
        self.raw: tuple[float, float, float, float] | None = None
        self.previous_ha: tuple[float, float, float, float] | None = None

    def update(
        self,
        day: date,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> tuple[float, float, float, float] | None:
        if self.day is None:
            self.day = day
            self.raw = (open_price, high_price, low_price, close_price)
            return None
        if day == self.day:
            assert self.raw is not None
            first_open, high, low, _ = self.raw
            self.raw = (first_open, max(high, high_price), min(low, low_price), close_price)
            return self.previous_ha
        if day < self.day:
            return self.previous_ha

        assert self.raw is not None
        raw_open, raw_high, raw_low, raw_close = self.raw
        ha_close = (raw_open + raw_high + raw_low + raw_close) / 4.0
        ha_open = (
            (raw_open + raw_close) / 2.0
            if self.previous_ha is None
            else (self.previous_ha[0] + self.previous_ha[3]) / 2.0
        )
        self.previous_ha = (
            ha_open,
            max(raw_high, ha_open, ha_close),
            min(raw_low, ha_open, ha_close),
            ha_close,
        )
        self.day = day
        self.raw = (open_price, high_price, low_price, close_price)
        return self.previous_ha

    def reset(self) -> None:
        self.day = None
        self.raw = None
        self.previous_ha = None


def _cross_signal(
    previous_close: float | None,
    previous_open: float | None,
    current_close: float,
    current_open: float,
) -> int:
    """Return 1 for the Pine long cross, -1 for the short cross, or 0."""
    if previous_close is None or previous_open is None:
        return 0
    if previous_close <= previous_open and current_close > current_open:
        return 1
    if previous_close >= previous_open and current_close < current_open:
        return -1
    return 0


class SmoothHaCandlesMtfV1(Strategy):
    """Trade crosses of smoothed previous-day Heikin-Ashi close and open.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite cross closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending.
    """

    def __init__(self, config: SmoothHaCandlesMtfV1Config) -> None:
        super().__init__(config)
        if config.higher_timeframe != "D":
            raise ValueError("higher_timeframe must be D")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sampler = _DailyHeikinAshiSampler()
        self._open_ma = _make_ma(config.ma_type, int(config.ma_length))
        self._close_ma = _make_ma(config.ma_type, int(config.ma_length))
        self._previous_open: float | None = None
        self._previous_close: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal == 0 or self._has_pending():
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> int:
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC).date()
        candle = self._sampler.update(
            day,
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if candle is None or not self.config.show_ma:
            return 0

        current_open = self._open_ma.update(candle[0])
        current_close = self._close_ma.update(candle[3])
        if current_open is None or current_close is None:
            return 0
        signal = _cross_signal(
            self._previous_close,
            self._previous_open,
            current_close,
            current_open,
        )
        self._previous_open = current_open
        self._previous_close = current_close
        return signal

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sampler.reset()
        self._open_ma.reset()
        self._close_ma.reset()
        self._previous_open = None
        self._previous_close = None
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import cos, exp, sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "eleven-moving-averages-crossover"


class _Series:
    """Maintain the minimum rolling state needed by the Pine MA variants."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.values: deque[float] = deque(maxlen=length)

    def append(self, value: float) -> None:
        self.values.append(value)

    def sma(self) -> float | None:
        if len(self.values) < self.length:
            return None
        return sum(self.values) / self.length

    def wma(self) -> float | None:
        if len(self.values) < self.length:
            return None
        denominator = self.length * (self.length + 1) / 2
        return sum((index + 1) * value for index, value in enumerate(self.values)) / denominator


class _Ema:
    """Pine-compatible EMA seeded by an SMA of the requested length."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed = _Series(length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            self.value = self._seed.sma()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _MovingAverageVariant:
    """Compute one of the eleven MA variants returned by the FMZ Pine function."""

    SUPPORTED_TYPES = {
        "SMA", "EMA", "WMA", "VWMA", "SMMA", "DEMA", "TEMA", "HullMA", "ZEMA", "TMA", "SSMA",
    }

    def __init__(self, ma_type: str, length: int) -> None:
        if ma_type not in self.SUPPORTED_TYPES:
            raise ValueError(f"Unsupported moving average type: {ma_type}")
        self.ma_type = ma_type
        self.length = length
        self._source = _Series(length)
        self._volume = _Series(length)
        self._source_volume = _Series(length)
        self._ema1 = _Ema(length)
        self._ema2 = _Ema(length)
        self._ema3 = _Ema(length)
        self._smma: float | None = None
        self._tma_second = _Series(length)
        self._hull_half = _Series(max(1, length // 2))
        self._hull_full = _Series(length)
        self._hull_final = _Series(max(1, round(sqrt(length))))
        self._previous_source = 0.0
        self._ssma_previous = 0.0
        self._ssma_previous_two = 0.0

    def update(self, source: float, volume: float) -> float | None:
        self._source.append(source)
        self._volume.append(volume)
        self._source_volume.append(source * volume)
        sma = self._source.sma()
        ema1 = self._ema1.update(source)
        ema2 = self._ema2.update(ema1) if ema1 is not None else None
        ema3 = self._ema3.update(ema2) if ema2 is not None else None

        if sma is not None:
            self._smma = sma if self._smma is None else (
                self._smma * (self.length - 1) + source
            ) / self.length

        self._tma_second.append(sma) if sma is not None else None
        tma = self._tma_second.sma()

        self._hull_half.append(source)
        self._hull_full.append(source)
        half_wma = self._hull_half.wma()
        full_wma = self._hull_full.wma()
        if half_wma is not None and full_wma is not None:
            self._hull_final.append(2.0 * half_wma - full_wma)
        hull = self._hull_final.wma()

        a1 = exp(-1.414 * 3.14159 / self.length)
        c2 = 2.0 * a1 * cos(1.414 * 3.14159 / self.length)
        c3 = -(a1 * a1)
        c1 = 1.0 - c2 - c3
        ssma = (
            c1 * (source + self._previous_source) / 2.0
            + c2 * self._ssma_previous
            + c3 * self._ssma_previous_two
        )
        self._previous_source = source
        self._ssma_previous_two = self._ssma_previous
        self._ssma_previous = ssma

        values = {
            "SMA": sma,
            "EMA": ema1,
            "WMA": self._source.wma(),
            "VWMA": self._vwma(),
            "SMMA": self._smma,
            "DEMA": None if ema1 is None or ema2 is None else 2.0 * ema1 - ema2,
            "TEMA": None if ema1 is None or ema2 is None or ema3 is None else 3.0 * (ema1 - ema2) + ema3,
            "HullMA": hull,
            "ZEMA": None if ema1 is None or ema2 is None else 2.0 * ema1 - ema2,
            "TMA": tma,
            "SSMA": ssma,
        }
        return values[self.ma_type]

    def _vwma(self) -> float | None:
        if len(self._volume.values) < self.length:
            return None
        total_volume = sum(self._volume.values)
        if total_volume == 0.0:
            return None
        return sum(self._source_volume.values) / total_volume


class ElevenMovingAveragesCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "ZEMA"
    fast_length: PositiveInt = 8
    slow_length: PositiveInt = 21
    fast_source: str = "close"
    slow_source: str = "close"
    pyramiding: PositiveInt = 1
    use_take_profit_long: bool = False
    use_take_profit_short: bool = False
    take_profit_long_pct: PositiveFloat = 3.0
    take_profit_short_pct: PositiveFloat = 30.0
    use_stop_loss_long: bool = False
    use_stop_loss_short: bool = False
    stop_loss_pct: PositiveFloat = 3.0
    fill_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # Legacy fixed 1 HYPE at the 61.133 USDT median daily close
    # (2026-05-22..2026-08-20) on the 100000 USDT starting balance at 1x.
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class ElevenMovingAveragesCrossover(Strategy):
    """Trade the FMZ fast/slow MA cross with its asymmetric entry behavior.

    The long signal creates a buy stop at the previous bar open, while the short
    signal creates a market sell. Opposite entries reverse the net position.
    Optional exits use the signal bar's prior high or low as the Pine anchor.

    V3: every opening order (market entry or buy-stop entry) is sized by the shared
    managed capital-fraction decision with the Runtime exposure snapshot; the legacy
    fixed 1-unit quantity maps to ``order_fraction`` = 1 x 61.133 USDT (median HYPEUSDT
    daily close 2026-05-22..2026-08-20) / 100000 USDT at 1x. A reversal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The anchor-based optional stops are
    off by default, so a migration-added ``fill_stop_loss_pct`` loss exit closes
    reduce-only when a completed bar breaches the percentage from the actual average
    fill, then latches (cancel open orders, keep closing) until flat with nothing pending.
    ``pyramiding`` is kept for source parity; the port holds one net position.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, fill_stop_loss_pct loss exit and exit latch.
    """

    _SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: ElevenMovingAveragesCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_source not in self._SOURCES or config.slow_source not in self._SOURCES:
            raise ValueError("Unsupported bar source")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _MovingAverageVariant(config.ma_type, int(config.fast_length))
        self._slow = _MovingAverageVariant(config.ma_type, int(config.slow_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_open: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._long_anchor: float | None = None
        self._short_anchor: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float | None] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prior_open = self._previous_open
        prior_high = self._previous_high
        prior_low = self._previous_low
        long_signal, short_signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._fill_stop_hit(bar)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_signal and prior_high is not None:
            self._long_anchor = prior_high
        if short_signal and prior_low is not None:
            self._short_anchor = prior_low

        if self._exit_triggered(
            bar,
            is_long,
            is_short,
            long_signal,
            short_signal,
            prior_high,
            prior_low,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            if is_short:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close, prior_open)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter_long(close, prior_open)
        elif short_signal and not is_short:
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close, None)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._submit_market(OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if self._exit_pending and self._is_flat() and not self._has_pending():
            self._exit_pending = False
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, prior_open = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if side == OrderSide.BUY:
            self._enter_long(close, prior_open)
        else:
            self._submit_market(OrderSide.SELL, close)

    def _fill_stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.fill_stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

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

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self._open_positions()

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        fast = self._fast.update(self._source(bar, self.config.fast_source), bar.volume.as_double())
        slow = self._slow.update(self._source(bar, self.config.slow_source), bar.volume.as_double())
        long_signal = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and fast is not None
            and slow is not None
            and self._previous_fast <= self._previous_slow
            and fast > slow
        )
        short_signal = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and fast is not None
            and slow is not None
            and self._previous_fast >= self._previous_slow
            and fast < slow
        )
        if fast is not None:
            self._previous_fast = fast
        if slow is not None:
            self._previous_slow = slow
        self._previous_open = bar.open.as_double()
        self._previous_high = bar.high.as_double()
        self._previous_low = bar.low.as_double()
        return long_signal, short_signal

    @staticmethod
    def _source(bar: Bar, source: str) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close + close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return values[source]

    def _exit_triggered(
        self,
        bar: Bar,
        is_long: bool,
        is_short: bool,
        long_signal: bool,
        short_signal: bool,
        previous_high: float | None,
        previous_low: float | None,
    ) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long and self._long_anchor is not None:
            tp = self._long_anchor * (1.0 + float(self.config.take_profit_long_pct) / 100.0)
            sl = self._long_anchor * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if self.config.use_take_profit_long and previous_high is not None and previous_high <= tp < high:
                return True
            if self.config.use_stop_loss_long and not long_signal and previous_low is not None and previous_low >= sl > low:
                return True
        if is_short and self._short_anchor is not None:
            tp = self._short_anchor * (1.0 - float(self.config.take_profit_short_pct) / 100.0)
            sl = self._short_anchor * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            if self.config.use_take_profit_short and previous_low is not None and previous_low >= tp > low:
                return True
            if self.config.use_stop_loss_short and not short_signal and previous_high is not None and previous_high <= sl < high:
                return True
        return False

    def _enter_long(self, close: float, prior_open: float | None) -> None:
        if prior_open is None or prior_open <= close:
            self._submit_market(OrderSide.BUY, close)
            return
        # Buy-stop entry: size at the trigger price the order would fill around.
        quantity = self._quantity(prior_open)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                trigger_price=self.instrument.make_price(prior_open),
            ),
        )

    def _submit_market(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast = _MovingAverageVariant(self.config.ma_type, int(self.config.fast_length))
        self._slow = _MovingAverageVariant(self.config.ma_type, int(self.config.slow_length))
        self._previous_fast = None
        self._previous_slow = None
        self._previous_open = None
        self._previous_high = None
        self._previous_low = None
        self._long_anchor = None
        self._short_anchor = None
        self._exit_pending = False
        self._deferred_entry = None

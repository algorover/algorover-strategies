from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "momentum-exhaustion-strategy"


class _SimpleMovingAverage:
    """Track a fixed-window arithmetic mean and return None until initialized."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.length:
            return None
        return sum(self.values) / self.length


class _ExponentialMovingAverage:
    """Track a Pine-compatible EMA seeded from the first available value."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _WilderAverage:
    """Track Pine's RMA, using an SMA seed followed by Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value


class MomentumExhaustionStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    exhaustion_length: PositiveInt = 30
    volume_length: PositiveInt = 30
    volume_sensitivity: PositiveFloat = 1.618
    short_ma_length: PositiveInt = 50
    mid_ma_length: PositiveInt = 150
    long_ma_length: PositiveInt = 300
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    oscillator_uses_sma: bool = False
    signal_uses_sma: bool = False
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 300
    initial_capital: PositiveFloat = 49999.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumExhaustionStrategy(Strategy):
    """Long-only daily exhaustion, moving-average, MACD, and RSI strategy.

    This ports FMZ 432365 at bar-close resolution. Exhaustion and MACD exits
    require the source volume expansion, while moving-average exits do not.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy full-balance notional
    maps to ``leverage x order_fraction`` of ``initial_capital``). The source has no loss
    exit, so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is
    checked on every completed bar; it cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MomentumExhaustionStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        if config.rsi_threshold >= 100.0:
            raise ValueError("rsi_threshold must be < 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._build_indicators()

    def _build_indicators(self) -> None:
        config = self.config
        self._clh_sma = _SimpleMovingAverage(int(config.exhaustion_length))
        self._exhaustion_sma = _SimpleMovingAverage(int(config.exhaustion_length))
        self._volume_sma = _SimpleMovingAverage(int(config.volume_length))
        self._short_sma = _SimpleMovingAverage(int(config.short_ma_length))
        self._mid_sma = _SimpleMovingAverage(int(config.mid_ma_length))
        self._long_sma = _SimpleMovingAverage(int(config.long_ma_length))
        self._fast_sma = _SimpleMovingAverage(int(config.fast_length))
        self._slow_sma = _SimpleMovingAverage(int(config.slow_length))
        self._signal_sma = _SimpleMovingAverage(int(config.signal_length))
        self._fast_ema = _ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = _ExponentialMovingAverage(int(config.slow_length))
        self._signal_ema = _ExponentialMovingAverage(int(config.signal_length))
        self._rsi_up = _WilderAverage(int(config.rsi_length))
        self._rsi_down = _WilderAverage(int(config.rsi_length))
        self._previous_close: float | None = None
        self._previous_exhaustion: float | None = None
        self._previous_exhaustion_sma: float | None = None
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._previous_short_sma: float | None = None
        self._previous_mid_sma: float | None = None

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
            self._update_values(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        enter_long, exit_long = signals
        if is_long:
            if exit_long:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if enter_long:
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return the ``(entry, exit)`` source predicates."""
        values = self._update_values(bar)
        return self.entry_signal(**values), self.exit_signal(**values)

    @staticmethod
    def crossed_above(
        previous_left: float | None,
        previous_right: float | None,
        left: float | None,
        right: float | None,
    ) -> bool:
        """Return true only for Pine's strict crossover transition."""
        return (
            previous_left is not None
            and previous_right is not None
            and left is not None
            and right is not None
            and left > right
            and previous_left <= previous_right
        )

    @staticmethod
    def crossed_below(
        previous_left: float | None,
        previous_right: float | None,
        left: float | None,
        right: float | None,
    ) -> bool:
        """Return true only for Pine's strict crossunder transition."""
        return (
            previous_left is not None
            and previous_right is not None
            and left is not None
            and right is not None
            and left < right
            and previous_left >= previous_right
        )

    @classmethod
    def entry_signal(cls, **values: float | None) -> bool:
        """Return the union of the source exhaustion and RSI entry predicates."""
        exhaustion_entry = cls.crossed_above(
            values["previous_exhaustion"],
            values["previous_exhaustion_sma"],
            values["exhaustion"],
            values["exhaustion_sma"],
        )
        mid_ma = values["mid_ma"]
        long_ma = values["long_ma"]
        long_term_sell = mid_ma is not None and long_ma is not None and mid_ma < long_ma
        rsi = values["rsi"]
        rsi_entry = rsi is not None and rsi < values["rsi_threshold"]
        volume_average = values["volume_average"]
        big_volume_value = (
            None
            if volume_average is None
            else volume_average * values["volume_sensitivity"]
        )
        volume_series_is_truthy = big_volume_value is not None and big_volume_value != 0.0
        return volume_series_is_truthy and (
            (exhaustion_entry and not long_term_sell) or rsi_entry
        )

    @classmethod
    def exit_signal(cls, **values: float | None) -> bool:
        """Return whether any source close-all predicate is active."""
        volume = values["volume"]
        volume_average = values["volume_average"]
        high_volume = (
            volume_average is not None
            and volume > volume_average * values["volume_sensitivity"]
        )
        exhaustion_exit = cls.crossed_below(
            values["previous_exhaustion"],
            values["previous_exhaustion_sma"],
            values["exhaustion"],
            values["exhaustion_sma"],
        )
        macd_exit = cls.crossed_below(
            values["previous_macd"],
            values["previous_signal"],
            values["macd"],
            values["signal"],
        )
        mid_term_exit = cls.crossed_below(
            values["previous_short_ma"],
            values["previous_mid_ma"],
            values["short_ma"],
            values["mid_ma"],
        )
        mid_ma = values["mid_ma"]
        long_ma = values["long_ma"]
        long_term_exit = mid_ma is not None and long_ma is not None and mid_ma < long_ma
        return (high_volume and (exhaustion_exit or macd_exit)) or mid_term_exit or long_term_exit

    def _update_values(self, bar: Bar) -> dict[str, float | None]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        clh = close + bar.low.as_double() + bar.high.as_double()
        clh_average = self._clh_sma.update(clh)
        exhaustion = None if clh_average in (None, 0.0) else (clh - clh_average) / clh_average
        exhaustion_average = None if exhaustion is None else self._exhaustion_sma.update(exhaustion)
        volume_average = self._volume_sma.update(volume)
        short_ma = self._short_sma.update(close)
        mid_ma = self._mid_sma.update(close)
        long_ma = self._long_sma.update(close)

        fast_sma = self._fast_sma.update(close)
        slow_sma = self._slow_sma.update(close)
        fast_ema = self._fast_ema.update(close)
        slow_ema = self._slow_ema.update(close)
        if self.config.oscillator_uses_sma:
            macd = None if fast_sma is None or slow_sma is None else fast_sma - slow_sma
        else:
            macd = fast_ema - slow_ema
        signal_sma = None if macd is None else self._signal_sma.update(macd)
        signal_ema = None if macd is None else self._signal_ema.update(macd)
        signal = signal_sma if self.config.signal_uses_sma else signal_ema

        rsi = None
        if self._previous_close is not None:
            change = close - self._previous_close
            average_up = self._rsi_up.update(max(change, 0.0))
            average_down = self._rsi_down.update(max(-change, 0.0))
            if average_up is not None and average_down is not None:
                if average_down == 0.0:
                    rsi = 100.0
                elif average_up == 0.0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - 100.0 / (1.0 + average_up / average_down)

        values = {
            "close": close,
            "volume": volume,
            "volume_average": volume_average,
            "volume_sensitivity": float(self.config.volume_sensitivity),
            "exhaustion": exhaustion,
            "exhaustion_sma": exhaustion_average,
            "previous_exhaustion": self._previous_exhaustion,
            "previous_exhaustion_sma": self._previous_exhaustion_sma,
            "short_ma": short_ma,
            "mid_ma": mid_ma,
            "long_ma": long_ma,
            "previous_short_ma": self._previous_short_sma,
            "previous_mid_ma": self._previous_mid_sma,
            "macd": macd,
            "signal": signal,
            "previous_macd": self._previous_macd,
            "previous_signal": self._previous_signal,
            "rsi": rsi,
            "rsi_threshold": float(self.config.rsi_threshold),
        }
        self._previous_close = close
        self._previous_exhaustion = exhaustion
        self._previous_exhaustion_sma = exhaustion_average
        self._previous_short_sma = short_ma
        self._previous_mid_sma = mid_ma
        self._previous_macd = macd
        self._previous_signal = signal
        return values

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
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


    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._build_indicators()

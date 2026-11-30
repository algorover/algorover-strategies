from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-trend-momentum-candlestick-pattern-strategy"


@dataclass(frozen=True)
class _SignalValues:
    """Values aligned to one completed source bar."""

    close: float
    ema: float | None
    awesome: float | None
    bullish_pattern: bool


class _SignalState:
    """Calculate the Pine series while retaining the previous candle."""

    def __init__(
        self,
        ema_length: int,
        ao_short_length: int,
        ao_long_length: int,
    ) -> None:
        self.ema_length = ema_length
        self.ao_short_length = ao_short_length
        self.ao_long_length = ao_long_length
        self._ema: float | None = None
        self._ema_seed: list[float] = []
        self._highs: deque[float] = deque(maxlen=ao_short_length)
        self._lows: deque[float] = deque(maxlen=ao_long_length)
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._previous_high: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> _SignalValues:
        """Update one bar and return the signal inputs for that bar."""
        bullish_pattern = (
            self._previous_open is not None
            and self._previous_close is not None
            and self._previous_high is not None
            and close > open_
            and self._previous_close < self._previous_open
            and open_ < self._previous_close
            and close > self._previous_high
        )

        self._highs.append(high)
        self._lows.append(low)
        ema = self._update_ema(close)
        awesome = self._awesome()

        self._previous_open = open_
        self._previous_close = close
        self._previous_high = high
        return _SignalValues(close, ema, awesome, bullish_pattern)

    def _update_ema(self, close: float) -> float | None:
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) < self.ema_length:
                return None
            self._ema = sum(self._ema_seed) / self.ema_length
            return self._ema
        alpha = 2.0 / (self.ema_length + 1.0)
        self._ema = alpha * close + (1.0 - alpha) * self._ema
        return self._ema

    def _awesome(self) -> float | None:
        if len(self._highs) < self.ao_short_length or len(self._lows) < self.ao_long_length:
            return None
        return (
            sum(self._highs) / self.ao_short_length
            - sum(self._lows) / self.ao_long_length
        )

    def reset(self) -> None:
        self.__init__(
            self.ema_length,
            self.ao_short_length,
            self.ao_long_length,
        )


class EmaTrendMomentumCandlestickPatternStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    ao_short_length: PositiveInt = 5
    ao_long_length: PositiveInt = 34
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000901


class EmaTrendMomentumCandlestickPatternStrategy(Strategy):
    """Long-only EMA, momentum, and bullish candle pattern strategy.

    Managed runtime contract: the single long entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the source fixed
    one-unit size maps to ``order_fraction``) and only while actually flat. The source
    close-relative stop is fixed on the entry signal close and re-anchored on later
    signals while long; after a restart without stop state it is rebuilt from the
    actual average fill. A stop latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending; no entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart stop rebuild
    and exit latch.
    """

    def __init__(
        self,
        config: EmaTrendMomentumCandlestickPatternStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            config.ema_length,
            config.ao_short_length,
            config.ao_long_length,
        )
        self._stop_anchor: float | None = None
        self._exit_pending = False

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        values = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short, or a long whose stop cannot be rebuilt, is closed.
        unprotected = in_position and (is_short or not self._rebuild_stop_if_missing())
        stop_hit = is_long and not unprotected and self._stop_touched(bar.low.as_double())
        if self._exit_pending or unprotected or stop_hit:
            self._stop_anchor = None
            if self._latch_exit(in_position):
                return
            is_long = False

        if not self._is_long_signal(values) or self._has_pending():
            return
        close = values.close
        if is_long:
            # Source behaviour: a new signal while long re-anchors the stop.
            self._stop_anchor = close
        elif self._enter(OrderSide.BUY, close):
            self._stop_anchor = close

    def _rebuild_stop_if_missing(self) -> bool:
        """Rebuild a missing stop (e.g. after restart) from the actual average fill."""
        if self._stop_anchor is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        average = max((float(p.avg_px_open) for p in positions), default=0.0)
        if average <= 0.0:
            return False
        self._stop_anchor = average
        return True

    def _update(self, bar: Bar) -> _SignalValues:
        return self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    @staticmethod
    def _is_long_signal(values: _SignalValues) -> bool:
        return (
            values.ema is not None
            and values.awesome is not None
            and values.bullish_pattern
            and values.close > values.ema
            and values.awesome > 0.0
        )

    @staticmethod
    def _stop_level(close: float, stop_loss_pct: float) -> float:
        """Return the close-relative Pine stop price for a signal bar."""
        return close * (1.0 - stop_loss_pct / 100.0)

    def _stop_touched(self, low: float) -> bool:
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        anchor = self._stop_anchor
        if anchor is None:
            return False
        return low * 100.0 <= anchor * (100.0 - float(self.config.stop_loss_pct))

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._stop_anchor = None
        self._exit_pending = False

from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-stochastic-rsi"


def _stop_breached(
    entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Return True when a completed bar breaches the percent stop from the actual entry.

    Compared scaled by 100 so an exact touch is not missed through float rounding; an
    unknown entry fails closed (exit rather than hold unprotected).
    """
    if entry is None:
        return True
    if is_long:
        return low * 100.0 <= entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= entry * (100.0 + stop_loss_pct)


class DualMovingAverageCrossoverStochasticRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_period: PositiveInt = 21
    long_sma_period: PositiveInt = 55
    rsi_period: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class DualMovingAverageCrossoverStochasticRsi(Strategy):
    """Long-only SMA trend strategy with Stochastic RSI entry and exit crosses.

    Strategy Refactor V3: the source fixed ``order_cash`` is replaced by the shared
    managed capital-fraction decision with the Runtime exposure snapshot (preset
    leverage 1 x order_fraction 0.001 of initial_capital 100000 keeps the source 100
    cash notional). V3 adds ``stop_loss_pct`` from the actual average entry price,
    checked on completed bars, with a persistent reduce-only exit latch.
    """

    def __init__(self, config: DualMovingAverageCrossoverStochasticRsiConfig) -> None:
        super().__init__(config)
        if config.short_sma_period >= config.long_sma_period:
            raise ValueError("short_sma_period must be less than long_sma_period")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.long_sma_period)
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        rsi_history_size = config.rsi_period + config.smooth_k + config.smooth_d + 2
        self._rsi_values: deque[float] = deque(maxlen=rsi_history_size)
        self._raw_stoch_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 1)
        self._exit_pending = False
        self._deferred_entry = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar)):
            if self._latch_exit(is_long):
                self._process_bar(bar, trade=False)
                return
        self._process_bar(bar, trade=True)

    def _stop_hit(self, bar: Bar) -> bool:
        return _stop_breached(
            self._entry_reference(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=True,
        )

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        close = bar.close.as_double()
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        self._update_indicators(close)
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()
        averages = self._current_smas()

        signal = 0
        if (
            trade
            and averages is not None
            and previous_k is not None
            and previous_d is not None
            and current_k is not None
            and current_d is not None
        ):
            signal = self._signal(
                short_sma=averages[0],
                long_sma=averages[1],
                previous_k=previous_k,
                previous_d=previous_d,
                current_k=current_k,
                current_d=current_d,
            )
        if signal != 0 and not self._has_pending():
            self._apply_signal(signal, close)

    def _update_indicators(self, close: float) -> None:
        self._closes.append(close)
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._seed_losses) / self.config.rsi_period
        else:
            period = self.config.rsi_period
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            ratio = self._average_gain / self._average_loss
            rsi = 100.0 - 100.0 / (1.0 + ratio)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.config.rsi_period:
            return
        window = list(self._rsi_values)[-self.config.rsi_period :]
        lowest = min(window)
        highest = max(window)
        raw_stoch = 0.0 if highest == lowest else 100.0 * (window[-1] - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw_stoch)
        if len(self._raw_stoch_values) == self.config.smooth_k:
            self._k_values.append(sum(self._raw_stoch_values) / self.config.smooth_k)

    def _current_smas(self) -> tuple[float, float] | None:
        if len(self._closes) < self.config.long_sma_period:
            return None
        closes = list(self._closes)
        short_sma = sum(closes[-self.config.short_sma_period :]) / self.config.short_sma_period
        long_sma = sum(closes) / self.config.long_sma_period
        return short_sma, long_sma

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / self.config.smooth_d

    def _signal(
        self,
        *,
        short_sma: float,
        long_sma: float,
        previous_k: float,
        previous_d: float,
        current_k: float,
        current_d: float,
    ) -> int:
        """Return 1 to enter long, -1 to close long, or 0 for no action."""
        crossed_up = previous_k <= previous_d and current_k > current_d
        crossed_down = previous_k >= previous_d and current_k < current_d
        if short_sma > long_sma and crossed_up and current_k < self.config.oversold_level:
            return 1
        if crossed_down and current_k > self.config.overbought_level:
            return -1
        return 0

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _apply_signal(self, signal: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if signal < 0:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long:
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
        self._exit_pending = False
        self._deferred_entry = None

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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


STRATEGY_SLUG = "dual-momentum-oscillator-smart-timing"

@dataclass(frozen=True)
class MomentumSnapshot:
    """Indicator values and bar-close signals produced by one update."""

    rsi: float | None
    stoch_k: float | None
    stoch_d: float | None
    buy: bool
    sell: bool


class DualMomentumSignal:
    """Pure bar-close implementation of the Pine RSI and stochastic signals."""

    def __init__(
        self,
        *,
        rsi_length: int,
        stoch_length: int,
        stoch_smooth_k: int,
        stoch_smooth_d: int,
        rsi_buy_threshold: float,
        stoch_buy_threshold: float,
        rsi_sell_threshold: float,
        stoch_sell_threshold: float,
    ) -> None:
        self.rsi_length = rsi_length
        self.stoch_length = stoch_length
        self.stoch_smooth_k = stoch_smooth_k
        self.stoch_smooth_d = stoch_smooth_d
        self.rsi_buy_threshold = rsi_buy_threshold
        self.stoch_buy_threshold = stoch_buy_threshold
        self.rsi_sell_threshold = rsi_sell_threshold
        self.stoch_sell_threshold = stoch_sell_threshold
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._highs: deque[float] = deque(maxlen=stoch_length)
        self._lows: deque[float] = deque(maxlen=stoch_length)
        self._raw_stoch: deque[float] = deque(maxlen=stoch_smooth_k)
        self._smoothed_k: deque[float] = deque(maxlen=stoch_smooth_d)

    def update(self, high: float, low: float, close: float) -> MomentumSnapshot:
        """Advance all indicators once and evaluate the source inequalities."""
        rsi = self._update_rsi(close)
        raw_stoch = self._update_stochastic(high, low, close)
        stoch_k = self._update_sma(self._raw_stoch, raw_stoch, self.stoch_smooth_k)
        stoch_d = self._update_sma(self._smoothed_k, stoch_k, self.stoch_smooth_d)
        ready = rsi is not None and stoch_k is not None
        buy = bool(
            ready
            and rsi < self.rsi_buy_threshold
            and stoch_k < self.stoch_buy_threshold
        )
        sell = bool(
            ready
            and rsi > self.rsi_sell_threshold
            and stoch_k > self.stoch_sell_threshold
        )
        return MomentumSnapshot(rsi=rsi, stoch_k=stoch_k, stoch_d=stoch_d, buy=buy, sell=sell)

    @staticmethod
    def _update_sma(values: deque[float], value: float | None, length: int) -> float | None:
        if value is None:
            return None
        values.append(value)
        if len(values) < length:
            return None
        return sum(values) / length

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_length
            self._average_loss = sum(self._seed_losses) / self.rsi_length
        else:
            weight = self.rsi_length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_length
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_length
        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _update_stochastic(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.stoch_length:
            return None
        lowest = min(self._lows)
        span = max(self._highs) - lowest
        if span == 0.0:
            return None
        return 100.0 * (close - lowest) / span

    def reset(self) -> None:
        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._smoothed_k.clear()


class DualMomentumOscillatorSmartTimingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    rsi_buy_threshold: PositiveFloat = 35.0
    stoch_buy_threshold: PositiveFloat = 20.0
    rsi_sell_threshold: PositiveFloat = 70.0
    stoch_sell_threshold: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMomentumOscillatorSmartTiming(Strategy):
    """Long-only hourly RSI and smoothed stochastic timing strategy.

    FMZ strategy 475313 enters when RSI is below 35 and smoothed stochastic
    percent K is below 20. It closes the long when RSI is above 70 and percent
    K is above 80. The source uses the chart timeframe, which is one hour in
    its embedded backtest specification.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit closes reduce-only
    when a completed bar low breaches the percentage below the actual average entry
    price; the stop and the source sell exit latch (cancel open orders, keep closing)
    until actually flat with nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMomentumOscillatorSmartTimingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = DualMomentumSignal(
            rsi_length=int(config.rsi_length),
            stoch_length=int(config.stoch_length),
            stoch_smooth_k=int(config.stoch_smooth_k),
            stoch_smooth_d=int(config.stoch_smooth_d),
            rsi_buy_threshold=float(config.rsi_buy_threshold),
            stoch_buy_threshold=float(config.stoch_buy_threshold),
            rsi_sell_threshold=float(config.rsi_sell_threshold),
            stoch_sell_threshold=float(config.stoch_sell_threshold),
        )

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
        snapshot = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and self._stop_hit(bar.low.as_double()):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if snapshot.sell and is_long:
            self._latch_exit(True)
            return
        if snapshot.buy and not is_long:
            self._enter(bar.close.as_double())

    def _stop_hit(self, low: float) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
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

    def _advance(self, bar: Bar) -> MomentumSnapshot:
        return self._signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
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

    def _enter(self, price: float) -> None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._exit_pending = False
